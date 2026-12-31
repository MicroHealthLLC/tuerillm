//! Unified `TLLM-INT8` Resident + Tiered MoE Engine (`Strata` + `Magnitude` + `LocalMaxxer` core).
//!
//! One engine shared across all MoE models instead of per-model storage/cache/routing copies:
//! - **Fits in VRAM (`Resident`)**: 100% GPU-resident `(p0, p1, p2)` bytes matching `tllm_int8_marlin.cu`
//!   and `tllm_int8_moe.cu`. Zero cache lookup, zero duplicate raw buffers.
//!   Dispatches zero-sort `launch_m1` at `M=1` and `BM=16` `launch_grouped` (94.6-98.6% DRAM ceiling) at `M>=2`.
//! - **Doesn't fit in VRAM (`Tiered`)**: keeps the **exact same `(p0, p1, p2)` bytes** in page-locked host RAM
//!   (`cuMemHostAlloc`) with a bounded VRAM slot pool and dedicated async H2D `CudaStream`.
//!   - **Zero repack on transfer** — direct PCIe DMA straight into reusable `(p0, p1, p2)` VRAM slots.
//!   - **LocalMaxxer slot policy**: `0.995` decayed use count + `1.5x + 0.5` hysteresis admission.
//!   - **Strata lookahead prefetch**: router-predicted upcoming experts are protected from eviction
//!     and staged asynchronously before the target layer executes.
//!   - **Wave execution**: when a step activates more unique experts than VRAM slots, splits cleanly
//!     into slot-sized waves so GPU execution never drops out or stalls incorrectly.

use std::ffi::c_void;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{sys as cu, CudaContext, CudaSlice, CudaStream, DevicePtr};

use crate::w4_marlin::{I8MoeKernels, I8tcKind, I8tcWeight};

/// Default per-token decay of expert use counts (LocalMaxxer `gmodel.rs`).
pub const DEFAULT_DECAY: f32 = 0.995;
/// Default multiplicative hysteresis margin for slot replacement (LocalMaxxer `gmodel.rs`).
pub const DEFAULT_HYST: f32 = 1.5;
/// Default additive hysteresis margin for slot replacement.
pub const DEFAULT_MARGIN: f32 = 0.5;
/// Default number of ticks lookahead-predicted experts stay protected from eviction.
pub const DEFAULT_PREFETCH_LEAD_TICKS: u64 = 2;
/// Default byte alignment used for `O_DIRECT` reads on NVMe/SSD block devices.
pub const NVME_DIRECT_ALIGN: usize = 4096;

/// Platform `O_DIRECT` open flag on Linux; `None` elsewhere.
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64",
        target_arch = "s390x",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    )
))]
const LINUX_O_DIRECT: Option<i32> = Some(0o0040000);
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const LINUX_O_DIRECT: Option<i32> = Some(0o0200000);
#[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
const LINUX_O_DIRECT: Option<i32> = Some(0o0100000);
#[cfg(not(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64",
        target_arch = "s390x",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "mips",
        target_arch = "mips64"
    )
)))]
const LINUX_O_DIRECT: Option<i32> = None;

/// Eviction, admission, and lookahead protection policy for tiered VRAM expert arenas.
#[derive(Debug, Clone, Copy)]
pub struct TieredSlotPolicy {
    pub decay: f32,
    pub hyst: f32,
    pub margin: f32,
    /// When `true`, misses are always loaded into VRAM slots (waves if needed);
    /// when `false`, misses that fail hysteresis can be routed to concurrent CPU compute.
    pub gpu_only: bool,
}

impl Default for TieredSlotPolicy {
    fn default() -> Self {
        Self { decay: DEFAULT_DECAY, hyst: DEFAULT_HYST, margin: DEFAULT_MARGIN, gpu_only: true }
    }
}

/// CPU-side slot table tracking which global experts sit in which reusable VRAM slots,
/// with LocalMaxxer decayed frequency + hysteresis and Strata lookahead protection.
#[derive(Debug)]
pub struct SlotTracker {
    n_experts: usize,
    n_slots: usize,
    /// `slot_to_exp[s] = Some(eid)` if slot `s` currently holds `eid`.
    slot_to_exp: Vec<Option<usize>>,
    /// `exp_to_slot[e] = Some(s)` if expert `e` is resident in slot `s`.
    exp_to_slot: Vec<Option<usize>>,
    /// Decayed frequency score per expert.
    use_count: Vec<f32>,
    /// Generation stamp of last access (tie-breaker for equal use_count).
    last_touch: Vec<u64>,
    /// Generation stamp marking lookahead-protected experts (`protected_until[e] >= tick`).
    protected_until: Vec<u64>,
    tick: u64,
    pub policy: TieredSlotPolicy,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub prefetches: u64,
}

/// Result of resolving one layer's routed experts against the slot tracker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotPlan {
    /// `(eid, slot)` transfers required before launching GPU compute for this wave.
    pub load: Vec<(usize, usize)>,
    /// Experts kept resident and active for this wave (`slot` already valid).
    pub active_resident: Vec<(usize, usize)>,
    /// Cold experts deferred to concurrent CPU compute (empty when `policy.gpu_only`).
    pub cpu_fallback: Vec<usize>,
    /// Remaining experts that did not fit in this wave (caller invokes another wave).
    pub deferred_wave: Vec<usize>,
}

impl SlotPlan {
    /// Empty no-op plan (used for `Resident` layers).
    #[inline]
    pub fn empty() -> Self {
        Self { load: Vec::new(), active_resident: Vec::new(), cpu_fallback: Vec::new(), deferred_wave: Vec::new() }
    }
}

/// Cache/streaming statistics reported by [`SlotTracker::stats`] and [`UnifiedMoeLayer::stats`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub prefetches: u64,
    /// Fraction of routed lookups satisfied from resident VRAM (`hits / (hits + misses)`).
    pub hit_rate: f64,
}

impl MoeStats {
    #[inline]
    pub fn from_counts(hits: u64, misses: u64, evictions: u64, prefetches: u64) -> Self {
        let total = hits + misses;
        let hit_rate = if total == 0 { 0.0 } else { hits as f64 / total as f64 };
        Self { hits, misses, evictions, prefetches, hit_rate }
    }

    #[inline]
    pub fn as_tuple(&self) -> (u64, u64, u64, u64, f64) {
        (self.hits, self.misses, self.evictions, self.prefetches, self.hit_rate)
    }
}

/// Complete wave schedule produced by [`SlotTracker::plan_waves`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveSchedule {
    /// Slot-sized waves covering all unique active experts.
    pub waves: Vec<SlotPlan>,
    /// Lookahead `(eid, slot)` prefetches planned after a single-wave step.
    pub prefetched: Vec<(usize, usize)>,
}

/// Summary returned by [`UnifiedMoeLayer::stage_and_protect`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageReport {
    /// `true` when the layer is 100% GPU-resident (instant no-op).
    pub resident: bool,
    /// Slot plan for Wave 1 (already staged into VRAM when `!resident`).
    pub wave: SlotPlan,
    /// Lookahead `(eid, slot)` prefetches staged for upcoming tokens/layers.
    pub prefetched: Vec<(usize, usize)>,
}

impl StageReport {
    #[inline]
    pub fn is_noop(&self) -> bool {
        self.resident
            || (self.wave.load.is_empty()
                && self.wave.active_resident.is_empty()
                && self.wave.cpu_fallback.is_empty()
                && self.wave.deferred_wave.is_empty()
                && self.prefetched.is_empty())
    }

    #[inline]
    pub fn needs_more_waves(&self) -> bool {
        !self.wave.deferred_wave.is_empty()
    }
}

/// Deduplicate expert ids while preserving first-seen order.
pub fn dedup_eids(eids: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(eids.len());
    for &e in eids {
        if !out.contains(&e) {
            out.push(e);
        }
    }
    out
}

impl SlotTracker {
    pub fn new(n_experts: usize, n_slots: usize, policy: TieredSlotPolicy) -> Self {
        Self {
            n_experts,
            n_slots,
            slot_to_exp: vec![None; n_slots],
            exp_to_slot: vec![None; n_experts],
            use_count: vec![0.0; n_experts],
            last_touch: vec![0; n_experts],
            protected_until: vec![0; n_experts],
            tick: 0,
            policy,
            hits: 0,
            misses: 0,
            evictions: 0,
            prefetches: 0,
        }
    }

    #[inline]
    pub fn resident_slot(&self, eid: usize) -> Option<usize> {
        self.exp_to_slot.get(eid).copied().flatten()
    }

    #[inline]
    pub fn n_slots(&self) -> usize {
        self.n_slots
    }

    /// Snapshot cache/streaming statistics `(hits, misses, evictions, prefetches)` and hit rate.
    #[inline]
    pub fn stats(&self) -> MoeStats {
        MoeStats::from_counts(self.hits, self.misses, self.evictions, self.prefetches)
    }

    /// Mark lookahead-predicted experts as protected from eviction for `lead_ticks` tokens
    /// without allocating or evicting any slots.
    pub fn protect_experts(&mut self, predicted: &[usize], lead_ticks: u64) {
        let until = self.tick + lead_ticks.max(1);
        for &e in predicted {
            if e < self.n_experts {
                self.protected_until[e] = self.protected_until[e].max(until);
            }
        }
    }

    /// Decay all expert frequencies once per decoded token.
    pub fn decay_step(&mut self) {
        self.tick += 1;
        let d = self.policy.decay;
        for c in &mut self.use_count {
            *c *= d;
        }
    }

    /// Protect lookahead-predicted experts from eviction for the next `lead_ticks` tokens
    /// and return `(eid, slot)` loads for any not currently resident that can safely take a slot.
    pub fn plan_prefetch(&mut self, predicted: &[usize], lead_ticks: u64, active_now: &[usize]) -> Vec<(usize, usize)> {
        let mut active = vec![false; self.n_experts];
        for &e in active_now {
            if e < self.n_experts {
                active[e] = true;
            }
        }
        let until = self.tick + lead_ticks.max(1);
        let mut loads = Vec::new();
        for &e in predicted {
            if e >= self.n_experts {
                continue;
            }
            self.protected_until[e] = self.protected_until[e].max(until);
            if self.exp_to_slot[e].is_some() {
                continue;
            }
            if let Some(slot) = self.pick_victim(&active, true) {
                let score = self.use_count[e] + 1.0;
                if let Some(old) = self.slot_to_exp[slot] {
                    if score <= self.use_count[old] * self.policy.hyst + self.policy.margin {
                        continue;
                    }
                    self.exp_to_slot[old] = None;
                    self.evictions += 1;
                }
                self.slot_to_exp[slot] = Some(e);
                self.exp_to_slot[e] = Some(slot);
                self.last_touch[e] = self.tick;
                loads.push((e, slot));
                self.prefetches += 1;
            }
        }
        loads
    }

    /// Resolve a set of unique routed experts for the current layer execution.
    pub fn plan_step(&mut self, unique_eids: &[usize]) -> SlotPlan {
        self.tick += 1;
        let mut active = vec![false; self.n_experts];
        for &e in unique_eids {
            if e < self.n_experts {
                active[e] = true;
                self.use_count[e] += 1.0;
                self.last_touch[e] = self.tick;
            }
        }

        let mut plan = SlotPlan {
            load: Vec::new(),
            active_resident: Vec::new(),
            cpu_fallback: Vec::new(),
            deferred_wave: Vec::new(),
        };

        // Pass 1: lock all currently resident hits so they cannot be evicted by a miss in this wave.
        let mut missing = Vec::new();
        for &e in unique_eids {
            if e >= self.n_experts {
                continue;
            }
            if let Some(slot) = self.exp_to_slot[e] {
                self.hits += 1;
                plan.active_resident.push((e, slot));
            } else {
                self.misses += 1;
                missing.push(e);
            }
        }

        // Track slots pinned by hits or loads already planned for this wave.
        let mut locked_slots = vec![false; self.n_slots];
        for &(_, s) in &plan.active_resident {
            locked_slots[s] = true;
        }

        // Pass 2: assign slots for missing experts.
        for e in missing {
            let slot = self.pick_victim_unlocked(&active, &locked_slots, true).or_else(|| {
                if self.policy.gpu_only {
                    self.pick_victim_unlocked(&active, &locked_slots, false)
                } else {
                    None
                }
            });
            let Some(slot) = slot else {
                if self.policy.gpu_only {
                    plan.deferred_wave.push(e);
                } else {
                    plan.cpu_fallback.push(e);
                }
                continue;
            };
            if let Some(old) = self.slot_to_exp[slot] {
                if !self.policy.gpu_only
                    && self.use_count[e] <= self.use_count[old] * self.policy.hyst + self.policy.margin
                {
                    plan.cpu_fallback.push(e);
                    continue;
                }
                self.exp_to_slot[old] = None;
                self.evictions += 1;
            }
            self.slot_to_exp[slot] = Some(e);
            self.exp_to_slot[e] = Some(slot);
            locked_slots[slot] = true;
            plan.load.push((e, slot));
        }

        plan
    }

    /// Assign slots for experts deferred from an earlier wave of the same logical step.
    /// Does not increment `tick`, `use_count`, `hits`, or `misses` (already accounted for in Wave 1).
    pub fn plan_deferred_wave(&mut self, deferred_eids: &[usize]) -> SlotPlan {
        let mut active = vec![false; self.n_experts];
        for &e in deferred_eids {
            if e < self.n_experts {
                active[e] = true;
            }
        }

        let mut plan = SlotPlan::empty();
        let mut missing = Vec::new();
        for &e in deferred_eids {
            if e >= self.n_experts {
                continue;
            }
            if let Some(slot) = self.exp_to_slot[e] {
                plan.active_resident.push((e, slot));
            } else {
                missing.push(e);
            }
        }

        let mut locked_slots = vec![false; self.n_slots];
        for &(_, s) in &plan.active_resident {
            locked_slots[s] = true;
        }

        for e in missing {
            let slot = self.pick_victim_unlocked(&active, &locked_slots, true).or_else(|| {
                if self.policy.gpu_only {
                    self.pick_victim_unlocked(&active, &locked_slots, false)
                } else {
                    None
                }
            });
            let Some(slot) = slot else {
                if self.policy.gpu_only {
                    plan.deferred_wave.push(e);
                } else {
                    plan.cpu_fallback.push(e);
                }
                continue;
            };
            if let Some(old) = self.slot_to_exp[slot] {
                if !self.policy.gpu_only
                    && self.use_count[e] <= self.use_count[old] * self.policy.hyst + self.policy.margin
                {
                    plan.cpu_fallback.push(e);
                    continue;
                }
                self.exp_to_slot[old] = None;
                self.evictions += 1;
            }
            self.slot_to_exp[slot] = Some(e);
            self.exp_to_slot[e] = Some(slot);
            self.last_touch[e] = self.tick;
            locked_slots[slot] = true;
            plan.load.push((e, slot));
        }

        plan
    }

    /// Plan a full tiered step: decay, protect lookahead hints, split into slot-sized waves
    /// when `unique(active_eids) > n_slots`, and plan prefetches for single-wave steps.
    pub fn plan_waves(
        &mut self,
        active_eids: &[usize],
        predicted_next_eids: &[usize],
        lead_ticks: u64,
    ) -> WaveSchedule {
        let unique = dedup_eids(active_eids);
        self.decay_step();
        if !predicted_next_eids.is_empty() {
            self.protect_experts(predicted_next_eids, lead_ticks);
        }
        let first = self.plan_step(&unique);
        if first.deferred_wave.is_empty() {
            let prefetched = if predicted_next_eids.is_empty() {
                Vec::new()
            } else {
                self.plan_prefetch(predicted_next_eids, lead_ticks, &unique)
            };
            return WaveSchedule { waves: vec![first], prefetched };
        }

        let mut deferred = first.deferred_wave.clone();
        let mut waves = vec![first];
        while !deferred.is_empty() && self.n_slots > 0 {
            let next = self.plan_deferred_wave(&deferred);
            if next.load.is_empty() && next.active_resident.is_empty() {
                break;
            }
            deferred = next.deferred_wave.clone();
            waves.push(next);
        }
        WaveSchedule { waves, prefetched: Vec::new() }
    }

    fn pick_victim(&self, active: &[bool], respect_protect: bool) -> Option<usize> {
        // Free slot always wins immediately.
        if let Some(i) = self.slot_to_exp.iter().position(Option::is_none) {
            return Some(i);
        }
        let mut best: Option<(usize, f32, u64)> = None;
        for (s, &oe) in self.slot_to_exp.iter().enumerate() {
            let Some(e) = oe else { continue };
            if active[e] {
                continue;
            }
            if respect_protect && self.protected_until[e] >= self.tick {
                continue;
            }
            let sc = self.use_count[e];
            let ts = self.last_touch[e];
            if best.is_none_or(|(_, bs, bts)| sc < bs || (sc == bs && ts < bts)) {
                best = Some((s, sc, ts));
            }
        }
        best.map(|(s, _, _)| s)
    }

    fn pick_victim_unlocked(&self, active: &[bool], locked: &[bool], respect_protect: bool) -> Option<usize> {
        if let Some(i) = self.slot_to_exp.iter().enumerate().position(|(s, o)| !locked[s] && o.is_none()) {
            return Some(i);
        }
        let mut best: Option<(usize, f32, u64)> = None;
        for (s, &oe) in self.slot_to_exp.iter().enumerate() {
            if locked[s] {
                continue;
            }
            let Some(e) = oe else { continue };
            if active[e] {
                continue;
            }
            if respect_protect && self.protected_until[e] >= self.tick {
                continue;
            }
            let sc = self.use_count[e];
            let ts = self.last_touch[e];
            if best.is_none_or(|(_, bs, bts)| sc < bs || (sc == bs && ts < bts)) {
                best = Some((s, sc, ts));
            }
        }
        best.map(|(s, _, _)| s)
    }
}

/// Page-locked host buffer holding canonical `(p0, p1, p2)` bytes for zero-repack PCIe DMA.
pub struct PinnedPlane {
    ptr: *mut u8,
    len: usize,
    pinned: bool,
    fallback: Vec<u8>,
}

// SAFETY: Read-only after initialization until `Drop`.
unsafe impl Send for PinnedPlane {}
unsafe impl Sync for PinnedPlane {}

impl PinnedPlane {
    pub fn from_bytes(src: &[u8]) -> Self {
        let len = src.len();
        if len == 0 {
            return Self { ptr: std::ptr::null_mut(), len: 0, pinned: false, fallback: Vec::new() };
        }
        if crate::driver_present() {
            let mut raw: *mut c_void = std::ptr::null_mut();
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host alloc/free
            let rc = unsafe { cu::cuMemHostAlloc(&mut raw, len, cu::CU_MEMHOSTALLOC_PORTABLE) };
            if rc == cu::CUresult::CUDA_SUCCESS && !raw.is_null() {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host copy
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), raw as *mut u8, len) };
                return Self { ptr: raw as *mut u8, len, pinned: true, fallback: Vec::new() };
            }
        }
        let mut fallback = src.to_vec();
        let ptr = fallback.as_mut_ptr();
        Self { ptr, len, pinned: false, fallback }
    }

    #[inline]
    pub fn slice(&self, off: usize, size: usize) -> &[u8] {
        assert!(off + size <= self.len);
        if self.pinned {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — bounds-checked pinned host view
            unsafe { std::slice::from_raw_parts(self.ptr.add(off), size) }
        } else {
            &self.fallback[off..off + size]
        }
    }

    #[inline]
    pub fn is_pinned(&self) -> bool {
        self.pinned
    }
}

impl Drop for PinnedPlane {
    fn drop(&mut self) {
        if self.pinned && !self.ptr.is_null() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host free
            unsafe {
                let _ = cu::cuMemFreeHost(self.ptr as *mut c_void);
            }
        }
    }
}

/// Alignment window covering `[off, off + len)` rounded outward to `align`-byte boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectAlign {
    /// Aligned starting file offset (`<= off`, multiple of `align`).
    pub aligned_off: u64,
    /// Aligned byte length (`>= head + len`, multiple of `align`).
    pub aligned_len: usize,
    /// Leading padding bytes before `off` inside the aligned read buffer.
    pub head: usize,
}

/// Compute an `align`-byte-aligned window covering `[off, off + len)`.
/// Returns `None` on arithmetic overflow.
pub fn direct_align_range(off: u64, len: usize, align: usize) -> Option<DirectAlign> {
    let a = align.max(1) as u64;
    let end = off.checked_add(len as u64)?;
    let head = off % a;
    let aligned_off = off - head;
    let tail_rem = end % a;
    let aligned_end = if tail_rem == 0 { end } else { end.checked_add(a - tail_rem)? };
    let aligned_len = usize::try_from(aligned_end - aligned_off).ok()?;
    Some(DirectAlign { aligned_off, aligned_len, head: head as usize })
}

#[cfg(unix)]
struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

#[cfg(unix)]
impl AlignedBuf {
    fn new(len: usize, align: usize) -> Result<Self> {
        let a = align.max(1);
        let layout = std::alloc::Layout::from_size_align(len, a)
            .with_context(|| format!("invalid aligned buffer layout (len={len}, align={a})"))?;
        if len == 0 {
            return Ok(Self { ptr: std::ptr::null_mut(), layout });
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — page-aligned zeroed scratch buffer for O_DIRECT reads
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Ok(Self { ptr, layout })
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.layout.size() == 0 {
            return &mut [];
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — initialized by alloc_zeroed with matching layout
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

#[cfg(unix)]
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.layout.size() > 0 && !self.ptr.is_null() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — free page-aligned O_DIRECT scratch buffer
            unsafe { std::alloc::dealloc(self.ptr, self.layout) };
        }
    }
}

/// Direct file-backed streaming reader for `(p0, p1, p2)` expert bytes when total model size
/// exceeds VRAM + pinned host RAM (e.g. `NemoChonk-422B`, `DeepSeek-V4.1-Flash` on a desktop).
///
/// Uses positional `FileExt::read_exact_at` on Unix with optional Linux `O_DIRECT` (with automatic
/// alignment bounce buffer and buffered fallback) to avoid OS page-cache thrashing.
pub struct NvmePlane {
    path: PathBuf,
    base_offset: u64,
    len: usize,
    file: File,
    direct_file: Option<File>,
    direct_enabled: bool,
    align: usize,
}

impl NvmePlane {
    /// Open `path` covering byte range `[base_offset, base_offset + len)` with default
    /// [`NVME_DIRECT_ALIGN`] alignment.
    pub fn open(path: impl AsRef<Path>, base_offset: u64, len: usize, use_direct: bool) -> Result<Self> {
        Self::open_with_align(path, base_offset, len, use_direct, NVME_DIRECT_ALIGN)
    }

    /// Open `path` covering byte range `[base_offset, base_offset + len)` with explicit power-of-two
    /// `align` for `O_DIRECT` reads. Falls back cleanly to buffered reads when `O_DIRECT` is
    /// unsupported by the OS or filesystem (e.g. `tmpfs`).
    pub fn open_with_align(
        path: impl AsRef<Path>,
        base_offset: u64,
        len: usize,
        use_direct: bool,
        align: usize,
    ) -> Result<Self> {
        if align == 0 || !align.is_power_of_two() {
            bail!("NvmePlane: alignment must be a non-zero power of two, got {align}");
        }
        let path_buf = path.as_ref().to_path_buf();
        let file =
            File::open(&path_buf).with_context(|| format!("NvmePlane: failed to open {}", path_buf.display()))?;
        let file_len =
            file.metadata().with_context(|| format!("NvmePlane: failed to stat {}", path_buf.display()))?.len();
        let end =
            base_offset.checked_add(len as u64).ok_or_else(|| anyhow::anyhow!("NvmePlane: offset + len overflow"))?;
        if end > file_len {
            bail!("NvmePlane: range [{base_offset}, {end}) exceeds file size {file_len} for {}", path_buf.display());
        }

        let direct_file = if use_direct { Self::try_open_direct(&path_buf) } else { None };
        let direct_enabled = direct_file.is_some();
        Ok(Self { path: path_buf, base_offset, len, file, direct_file, direct_enabled, align })
    }

    #[cfg(unix)]
    fn try_open_direct(path: &Path) -> Option<File> {
        use std::fs::OpenOptions;
        use std::os::unix::fs::OpenOptionsExt;
        let flag = LINUX_O_DIRECT?;
        OpenOptions::new().read(true).custom_flags(flag).open(path).ok()
    }

    #[cfg(not(unix))]
    fn try_open_direct(_path: &Path) -> Option<File> {
        None
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn is_direct(&self) -> bool {
        self.direct_enabled
    }

    #[inline]
    pub fn base_offset(&self) -> u64 {
        self.base_offset
    }

    #[inline]
    pub fn align(&self) -> usize {
        self.align
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Read `size` bytes starting at logical plane offset `off` into a new `Vec<u8>`.
    pub fn read_slice(&self, off: usize, size: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; size];
        self.read_slice_into(off, &mut buf)?;
        Ok(buf)
    }

    /// Read `dst.len()` bytes starting at logical plane offset `off` into `dst`.
    /// Attempts `O_DIRECT` when enabled (zero-copy if already aligned, else via an aligned scratch
    /// buffer) and falls back cleanly to buffered `FileExt::read_exact_at` if direct I/O fails.
    pub fn read_slice_into(&self, off: usize, dst: &mut [u8]) -> Result<()> {
        let end = off.checked_add(dst.len()).ok_or_else(|| anyhow::anyhow!("NvmePlane: read range overflow"))?;
        if end > self.len {
            bail!("NvmePlane: read [{off}, {end}) out of bounds for plane len {} ({})", self.len, self.path.display());
        }
        if dst.is_empty() {
            return Ok(());
        }
        let file_off = self
            .base_offset
            .checked_add(off as u64)
            .ok_or_else(|| anyhow::anyhow!("NvmePlane: file offset overflow"))?;
        self.read_exact_at_impl(file_off, dst)
    }

    #[cfg(unix)]
    fn read_exact_at_impl(&self, file_off: u64, dst: &mut [u8]) -> Result<()> {
        use std::io::ErrorKind;
        use std::os::unix::fs::FileExt;

        if let Some(ref df) = self.direct_file {
            let align_u64 = self.align as u64;
            let dst_aligned = (dst.as_ptr() as usize).is_multiple_of(self.align);
            let off_aligned = file_off.is_multiple_of(align_u64);
            let len_aligned = dst.len().is_multiple_of(self.align);
            if dst_aligned && off_aligned && len_aligned {
                if df.read_exact_at(dst, file_off).is_ok() {
                    return Ok(());
                }
            } else if let Some(al) = direct_align_range(file_off, dst.len(), self.align) {
                if let Ok(mut scratch) = AlignedBuf::new(al.aligned_len, self.align) {
                    let buf = scratch.as_mut_slice();
                    let need = al.head + dst.len();
                    let mut got = 0usize;
                    let mut ok = true;
                    while got < need {
                        match df.read_at(&mut buf[got..], al.aligned_off + got as u64) {
                            Ok(0) => {
                                ok = false;
                                break;
                            }
                            Ok(n) => got += n,
                            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        dst.copy_from_slice(&buf[al.head..need]);
                        return Ok(());
                    }
                }
            }
        }

        self.file
            .read_exact_at(dst, file_off)
            .with_context(|| format!("NvmePlane: read_exact_at failed at offset {file_off} on {}", self.path.display()))
    }

    #[cfg(not(unix))]
    fn read_exact_at_impl(&self, _file_off: u64, _dst: &mut [u8]) -> Result<()> {
        bail!("NvmePlane: positional reads require a Unix target")
    }
}

/// GPU-resident `(p0, p1, p2)` backing for one MoE matrix (all experts fit in VRAM).
pub struct ResidentI8Matrix {
    pub kind: I8tcKind,
    pub n_in: usize,
    pub n_out: usize,
    pub p0_ptrs: CudaSlice<u64>,
    pub p1_ptrs: CudaSlice<u64>,
    pub p2_ptrs: Option<CudaSlice<u64>>,
    _weights: Vec<I8tcWeight>,
}

/// Tiered `(p0, p1, p2)` backing for one MoE matrix (pinned host RAM + bounded VRAM slot arena).
pub struct TieredI8Matrix {
    pub kind: I8tcKind,
    pub n_in: usize,
    pub n_out: usize,
    pub n_experts: usize,
    pub b0: usize,
    pub b1: usize,
    pub b2: usize,
    host_p0: PinnedPlane,
    host_p1: PinnedPlane,
    host_p2: Option<PinnedPlane>,
    slot_p0: CudaSlice<u8>,
    slot_p1: CudaSlice<u8>,
    slot_p2: Option<CudaSlice<u8>>,
    p0_host_tbl: Vec<u64>,
    p1_host_tbl: Vec<u64>,
    p2_host_tbl: Option<Vec<u64>>,
    pub p0_ptrs: CudaSlice<u64>,
    pub p1_ptrs: CudaSlice<u64>,
    pub p2_ptrs: Option<CudaSlice<u64>>,
    h2d: Arc<CudaStream>,
}

/// Unified MoE matrix: either 100% resident in VRAM or tiered with zero-repack PCIe streaming.
#[allow(clippy::large_enum_variant)]
pub enum UnifiedI8Matrix {
    Resident(ResidentI8Matrix),
    Tiered(TieredI8Matrix),
}

impl UnifiedI8Matrix {
    /// Wrap already-repacked resident `I8tcWeight` experts into a zero-overhead `Resident` matrix.
    /// `global_indices` maps each entry of `weights` to its global expert id (foreign EP slots stay `0`).
    pub fn from_resident(
        s: &Arc<CudaStream>,
        kind: I8tcKind,
        n_in: usize,
        n_out: usize,
        n_experts: usize,
        weights: Vec<I8tcWeight>,
        global_indices: &[usize],
    ) -> Result<Self> {
        if weights.len() != global_indices.len() {
            bail!("UnifiedI8Matrix::from_resident: weights/indices length mismatch");
        }
        let mut p0 = vec![0u64; n_experts];
        let mut p1 = vec![0u64; n_experts];
        let has_p2 = weights.iter().any(|w| w.p2.is_some());
        let mut p2 = has_p2.then(|| vec![0u64; n_experts]);
        for (w, &gid) in weights.iter().zip(global_indices) {
            if gid >= n_experts {
                continue;
            }
            p0[gid] = w.p0.device_ptr(s).0;
            p1[gid] = w.p1.device_ptr(s).0;
            if let (Some(ref mut v), Some(ref b2)) = (&mut p2, &w.p2) {
                v[gid] = b2.device_ptr(s).0;
            }
        }
        Ok(Self::Resident(ResidentI8Matrix {
            kind,
            n_in,
            n_out,
            p0_ptrs: s.clone_htod(&p0)?,
            p1_ptrs: s.clone_htod(&p1)?,
            p2_ptrs: p2.as_deref().map(|v| s.clone_htod(v)).transpose()?,
            _weights: weights,
        }))
    }

    /// Build a zero-repack tiered matrix backed by pinned host RAM and `n_slots` reusable VRAM slots.
    #[allow(clippy::too_many_arguments)]
    pub fn from_tiered_bytes(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        kind: I8tcKind,
        n_in: usize,
        n_out: usize,
        n_experts: usize,
        n_slots: usize,
        b0: usize,
        b1: usize,
        b2: usize,
        raw_p0: &[u8],
        raw_p1: &[u8],
        raw_p2: Option<&[u8]>,
    ) -> Result<Self> {
        let slot_p0 = s.alloc_zeros::<u8>(n_slots * b0)?;
        let slot_p1 = s.alloc_zeros::<u8>(n_slots * b1)?;
        let slot_p2 = (b2 > 0).then(|| s.alloc_zeros::<u8>(n_slots * b2)).transpose()?;
        let p0_host_tbl = vec![0u64; n_experts];
        let p1_host_tbl = vec![0u64; n_experts];
        let p2_host_tbl = (b2 > 0).then(|| vec![0u64; n_experts]);
        let p0_ptrs = s.alloc_zeros::<u64>(n_experts)?;
        let p1_ptrs = s.alloc_zeros::<u64>(n_experts)?;
        let p2_ptrs = (b2 > 0).then(|| s.alloc_zeros::<u64>(n_experts)).transpose()?;
        let h2d = ctx.new_stream()?;
        Ok(Self::Tiered(TieredI8Matrix {
            kind,
            n_in,
            n_out,
            n_experts,
            b0,
            b1,
            b2,
            host_p0: PinnedPlane::from_bytes(raw_p0),
            host_p1: PinnedPlane::from_bytes(raw_p1),
            host_p2: raw_p2.map(PinnedPlane::from_bytes),
            slot_p0,
            slot_p1,
            slot_p2,
            p0_host_tbl,
            p1_host_tbl,
            p2_host_tbl,
            p0_ptrs,
            p1_ptrs,
            p2_ptrs,
            h2d,
        }))
    }

    #[inline]
    pub fn kind(&self) -> I8tcKind {
        match self {
            Self::Resident(r) => r.kind,
            Self::Tiered(t) => t.kind,
        }
    }

    #[inline]
    pub fn dims(&self) -> (usize, usize) {
        match self {
            Self::Resident(r) => (r.n_in, r.n_out),
            Self::Tiered(t) => (t.n_in, t.n_out),
        }
    }

    /// Stage `(eid, slot)` experts into VRAM over the dedicated async H2D stream and sync pointer tables.
    /// No-op for `Resident`.
    pub fn stage_loads(&mut self, compute: &Arc<CudaStream>, loads: &[(usize, usize)]) -> Result<()> {
        let Self::Tiered(t) = self else {
            return Ok(());
        };
        if loads.is_empty() {
            return Ok(());
        }
        let base0 = t.slot_p0.device_ptr(compute).0;
        let base1 = t.slot_p1.device_ptr(compute).0;
        let base2 = t.slot_p2.as_ref().map(|p| p.device_ptr(compute).0).unwrap_or(0);
        for &(eid, slot) in loads {
            if eid >= t.n_experts {
                continue;
            }
            // Clear any previous owner of this slot so stale pointers are never dereferenced.
            let p0_addr = base0 + (slot * t.b0) as u64;
            let p1_addr = base1 + (slot * t.b1) as u64;
            let p2_addr = base2 + (slot * t.b2) as u64;
            for v in &mut t.p0_host_tbl {
                if *v == p0_addr {
                    *v = 0;
                }
            }
            for v in &mut t.p1_host_tbl {
                if *v == p1_addr {
                    *v = 0;
                }
            }
            if let Some(ref mut v2) = t.p2_host_tbl {
                for v in v2.iter_mut() {
                    if *v == p2_addr {
                        *v = 0;
                    }
                }
            }
            t.h2d.memcpy_htod(
                t.host_p0.slice(eid * t.b0, t.b0),
                &mut t.slot_p0.slice_mut(slot * t.b0..(slot + 1) * t.b0),
            )?;
            t.h2d.memcpy_htod(
                t.host_p1.slice(eid * t.b1, t.b1),
                &mut t.slot_p1.slice_mut(slot * t.b1..(slot + 1) * t.b1),
            )?;
            if let (Some(hp2), Some(sp2), Some(tbl2)) = (&t.host_p2, &mut t.slot_p2, &mut t.p2_host_tbl) {
                t.h2d.memcpy_htod(hp2.slice(eid * t.b2, t.b2), &mut sp2.slice_mut(slot * t.b2..(slot + 1) * t.b2))?;
                tbl2[eid] = p2_addr;
            }
            t.p0_host_tbl[eid] = p0_addr;
            t.p1_host_tbl[eid] = p1_addr;
        }
        t.h2d.synchronize()?;
        compute.memcpy_htod(&t.p0_host_tbl, &mut t.p0_ptrs)?;
        compute.memcpy_htod(&t.p1_host_tbl, &mut t.p1_ptrs)?;
        if let (Some(tbl2), Some(d2)) = (&t.p2_host_tbl, &mut t.p2_ptrs) {
            compute.memcpy_htod(tbl2, d2)?;
        }
        Ok(())
    }

    /// Execute `M=1` via zero-sort, zero-atomic `launch_m1` or `M>1` via `BM=16` `launch_grouped`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        k: &I8MoeKernels,
        s: &Arc<CudaStream>,
        m: usize,
        out: &mut CudaSlice<f32>,
        act_q8: &CudaSlice<u8>,
        eids: &CudaSlice<u32>,
        tiles: &CudaSlice<u32>,
        tmeta: &CudaSlice<u32>,
        perm: &CudaSlice<u32>,
        weights: Option<&CudaSlice<f32>>,
        top_k: usize,
        max_tiles: usize,
        x_per_pair: bool,
        accum_out: bool,
    ) -> Result<()> {
        let (kind, n_in, n_out, p0, p1, p2) = match self {
            Self::Resident(r) => (r.kind, r.n_in, r.n_out, &r.p0_ptrs, &r.p1_ptrs, r.p2_ptrs.as_ref()),
            Self::Tiered(t) => (t.kind, t.n_in, t.n_out, &t.p0_ptrs, &t.p1_ptrs, t.p2_ptrs.as_ref()),
        };
        if m == 1 {
            k.launch_m1(s, kind, out, act_q8, eids, p0, p1, p2, weights, n_in, n_out, top_k, x_per_pair, accum_out)
        } else {
            k.launch_grouped(
                s, kind, out, act_q8, tiles, tmeta, perm, p0, p1, p2, weights, n_in, n_out, top_k, max_tiles,
                x_per_pair, accum_out,
            )
        }
    }
}

/// Unified MoE layer combining `(gate, up, down)` matrices with a shared [`SlotTracker`]
/// and optional router lookahead hints (`prefetch_experts`).
pub struct UnifiedMoeLayer {
    pub gate: Option<UnifiedI8Matrix>,
    pub up: UnifiedI8Matrix,
    pub down: UnifiedI8Matrix,
    pub tracker: SlotTracker,
    /// Optional router lookahead hints (predicted expert ids for the next layer/token).
    pub prefetch_experts: Option<Vec<usize>>,
    /// Number of ticks lookahead-predicted experts remain protected from eviction.
    pub prefetch_lead_ticks: u64,
}

impl UnifiedMoeLayer {
    pub fn new(
        gate: Option<UnifiedI8Matrix>,
        up: UnifiedI8Matrix,
        down: UnifiedI8Matrix,
        tracker: SlotTracker,
    ) -> Self {
        Self { gate, up, down, tracker, prefetch_experts: None, prefetch_lead_ticks: DEFAULT_PREFETCH_LEAD_TICKS }
    }

    /// True iff all present matrices (`gate`, `up`, `down`) are 100% GPU-resident.
    #[inline]
    pub fn is_resident(&self) -> bool {
        let gate_ok = self.gate.as_ref().is_none_or(|g| matches!(g, UnifiedI8Matrix::Resident(_)));
        gate_ok && matches!(self.up, UnifiedI8Matrix::Resident(_)) && matches!(self.down, UnifiedI8Matrix::Resident(_))
    }

    /// True iff at least one matrix is backed by a tiered VRAM slot pool.
    #[inline]
    pub fn is_tiered(&self) -> bool {
        !self.is_resident()
    }

    /// Update stored router lookahead hints for subsequent [`Self::stage_and_protect`] calls.
    #[inline]
    pub fn set_prefetch_experts(&mut self, hints: Option<Vec<usize>>) {
        self.prefetch_experts = hints;
    }

    /// Snapshot cache/streaming statistics `(hits, misses, evictions, prefetches)` and hit rate.
    #[inline]
    pub fn stats(&self) -> MoeStats {
        self.tracker.stats()
    }

    fn stage_matrices(&mut self, compute: &Arc<CudaStream>, loads: &[(usize, usize)]) -> Result<()> {
        if loads.is_empty() {
            return Ok(());
        }
        if let Some(ref mut g) = self.gate {
            g.stage_loads(compute, loads)?;
        }
        self.up.stage_loads(compute, loads)?;
        self.down.stage_loads(compute, loads)?;
        Ok(())
    }

    /// Prepare this layer for execution:
    /// - **`Resident`**: instant no-op (no cache lookup, no decay, no DMA).
    /// - **`Tiered`**: decays frequencies, protects `predicted_next_eids` (falling back to
    ///   `self.prefetch_experts` when empty), stages Wave 1 misses over the async H2D stream,
    ///   and stages non-active lookahead prefetches when the active set fits in a single wave.
    ///   When `active_unique > n_slots`, `report.wave.deferred_wave` lists the remaining experts
    ///   to be staged via [`Self::stage_deferred_wave`] (or drive automatically via [`Self::run_waves`]).
    pub fn stage_and_protect(
        &mut self,
        compute: &Arc<CudaStream>,
        active_eids: &[usize],
        predicted_next_eids: &[usize],
    ) -> Result<StageReport> {
        if self.is_resident() {
            return Ok(StageReport { resident: true, wave: SlotPlan::empty(), prefetched: Vec::new() });
        }
        let unique = dedup_eids(active_eids);
        let stored_hints = self.prefetch_experts.as_deref().unwrap_or(&[]).to_vec();
        let hints = if !predicted_next_eids.is_empty() { predicted_next_eids } else { &stored_hints };

        self.tracker.decay_step();
        if !hints.is_empty() {
            self.tracker.protect_experts(hints, self.prefetch_lead_ticks);
        }
        let wave = self.tracker.plan_step(&unique);
        self.stage_matrices(compute, &wave.load)?;

        let prefetched = if wave.deferred_wave.is_empty() && !hints.is_empty() {
            let loads = self.tracker.plan_prefetch(hints, self.prefetch_lead_ticks, &unique);
            self.stage_matrices(compute, &loads)?;
            loads
        } else {
            Vec::new()
        };

        Ok(StageReport { resident: false, wave, prefetched })
    }

    /// Stage the next wave of experts deferred from a previous wave of the same logical step.
    pub fn stage_deferred_wave(&mut self, compute: &Arc<CudaStream>, deferred_eids: &[usize]) -> Result<SlotPlan> {
        if self.is_resident() || deferred_eids.is_empty() {
            return Ok(SlotPlan::empty());
        }
        let plan = self.tracker.plan_deferred_wave(deferred_eids);
        self.stage_matrices(compute, &plan.load)?;
        Ok(plan)
    }

    /// Execute `f` across one or more slot-sized waves until every unique active expert has run.
    /// For `Resident` layers, calls `f` once with an empty [`SlotPlan`].
    pub fn run_waves<F>(
        &mut self,
        compute: &Arc<CudaStream>,
        active_eids: &[usize],
        predicted_next_eids: &[usize],
        mut f: F,
    ) -> Result<usize>
    where
        F: FnMut(&Self, &SlotPlan) -> Result<()>,
    {
        if self.is_resident() {
            let empty = SlotPlan::empty();
            f(self, &empty)?;
            return Ok(1);
        }
        let report = self.stage_and_protect(compute, active_eids, predicted_next_eids)?;
        let mut plan = report.wave;
        let mut waves = 0usize;
        loop {
            waves += 1;
            f(self, &plan)?;
            if plan.deferred_wave.is_empty() {
                break;
            }
            if self.tracker.n_slots() == 0 {
                bail!("UnifiedMoeLayer::run_waves: deferred experts remain with n_slots == 0");
            }
            let next = std::mem::take(&mut plan.deferred_wave);
            plan = self.stage_deferred_wave(compute, &next)?;
            if plan.load.is_empty() && plan.active_resident.is_empty() {
                break;
            }
        }
        Ok(waves)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_test_path(label: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("tllm_unified_moe_{}_{}_{}.bin", label, std::process::id(), seq))
    }

    #[test]
    fn slot_tracker_decay_hysteresis_and_protection() {
        let mut tr = SlotTracker::new(8, 3, TieredSlotPolicy { gpu_only: true, ..Default::default() });
        let p0 = tr.plan_step(&[0, 1, 2]);
        assert_eq!(p0.load.len(), 3);
        assert!(p0.deferred_wave.is_empty());

        // Hits stay locked and don't trigger loads.
        let p1 = tr.plan_step(&[0, 1, 2]);
        assert!(p1.load.is_empty());
        assert_eq!(p1.active_resident.len(), 3);
        assert_eq!(tr.hits, 3);

        // Boost expert 0 and protect expert 1 via lookahead.
        for _ in 0..5 {
            tr.decay_step();
            let _ = tr.plan_step(&[0]);
        }
        let pre = tr.plan_prefetch(&[1], 4, &[0]);
        assert!(pre.is_empty(), "expert 1 is already resident");

        // New miss expert 3 must evict expert 2 (coldest, unprotected), never 0 or 1.
        let p2 = tr.plan_step(&[0, 3]);
        assert_eq!(p2.load.len(), 1);
        assert_eq!(p2.load[0].0, 3);
        assert!(tr.resident_slot(0).is_some());
        assert!(tr.resident_slot(1).is_some());
        assert!(tr.resident_slot(2).is_none());
        assert!(tr.resident_slot(3).is_some());

        // Wave overflow when active unique experts > slots (5 > 3).
        let pw = tr.plan_step(&[0, 1, 2, 3, 4]);
        assert_eq!(pw.active_resident.len() + pw.load.len(), 3);
        assert_eq!(pw.deferred_wave.len(), 2);
    }

    #[test]
    fn slot_tracker_cpu_overlap_respects_hysteresis() {
        let mut tr = SlotTracker::new(4, 2, TieredSlotPolicy { gpu_only: false, hyst: 1.5, margin: 0.5, decay: 0.995 });
        let _ = tr.plan_step(&[0, 1]);
        for _ in 0..10 {
            let _ = tr.plan_step(&[0, 1]);
        }
        // Cold expert 2 should fall back to CPU rather than thrash hot experts 0 and 1.
        let p = tr.plan_step(&[2]);
        assert!(p.load.is_empty());
        assert_eq!(p.cpu_fallback, vec![2]);
        assert!(tr.resident_slot(0).is_some());
        assert!(tr.resident_slot(1).is_some());
    }

    #[test]
    fn direct_align_range_handles_aligned_unaligned_and_empty() {
        assert_eq!(
            direct_align_range(4096, 8192, 4096),
            Some(DirectAlign { aligned_off: 4096, aligned_len: 8192, head: 0 })
        );
        assert_eq!(
            direct_align_range(4100, 100, 4096),
            Some(DirectAlign { aligned_off: 4096, aligned_len: 4096, head: 4 })
        );
        assert_eq!(
            direct_align_range(4095, 2, 4096),
            Some(DirectAlign { aligned_off: 0, aligned_len: 8192, head: 4095 })
        );
        assert_eq!(
            direct_align_range(123, 0, 4096),
            Some(DirectAlign { aligned_off: 0, aligned_len: 4096, head: 123 })
        );
    }

    #[cfg(unix)]
    #[test]
    fn nvme_plane_read_slice_buffered_and_direct_with_base_offset() {
        let total_len = NVME_DIRECT_ALIGN * 4 + 333;
        let data: Vec<u8> = (0..total_len).map(|i| ((i * 31 + 17) & 0xff) as u8).collect();
        let path = temp_test_path("nvme_plane");
        std::fs::write(&path, &data).expect("write temp file");

        let base = 137u64;
        let plane_len = total_len - base as usize;
        for use_direct in [false, true] {
            let plane = NvmePlane::open(&path, base, plane_len, use_direct).expect("open NvmePlane");
            assert_eq!(plane.len(), plane_len);
            assert!(!plane.is_empty());
            assert_eq!(plane.base_offset(), base);
            assert_eq!(plane.align(), NVME_DIRECT_ALIGN);

            // Zero-length read.
            assert!(plane.read_slice(0, 0).expect("empty read").is_empty());

            // Unaligned read spanning multiple 4 KiB blocks.
            let off = 3900;
            let sz = NVME_DIRECT_ALIGN * 2 + 211;
            let got = plane.read_slice(off, sz).expect("spanning read");
            let abs = base as usize + off;
            assert_eq!(got, data[abs..abs + sz]);

            // Block-aligned read into caller buffer.
            let aligned_off = NVME_DIRECT_ALIGN - base as usize;
            let mut aligned_buf = vec![0u8; NVME_DIRECT_ALIGN];
            plane.read_slice_into(aligned_off, &mut aligned_buf).expect("aligned read_slice_into");
            assert_eq!(aligned_buf, data[NVME_DIRECT_ALIGN..NVME_DIRECT_ALIGN * 2]);

            // Tail read right up to EOF.
            let tail_off = plane_len - 500;
            let tail = plane.read_slice(tail_off, 500).expect("tail read");
            assert_eq!(tail, data[data.len() - 500..]);

            // Out-of-bounds read must fail cleanly.
            assert!(plane.read_slice(plane_len - 10, 11).is_err());
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn nvme_plane_rejects_short_file_and_bad_align() {
        let path = temp_test_path("nvme_err");
        std::fs::write(&path, [1u8; 64]).expect("write temp file");
        assert!(NvmePlane::open(&path, 0, 65, false).is_err());
        assert!(NvmePlane::open(&path, 32, 33, false).is_err());
        assert!(NvmePlane::open_with_align(&path, 0, 16, false, 0).is_err());
        assert!(NvmePlane::open_with_align(&path, 0, 16, false, 3000).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn unified_moe_wave_splitting_and_stats() {
        assert_eq!(MoeStats::from_counts(0, 0, 0, 0).hit_rate, 0.0);
        assert_eq!(dedup_eids(&[3, 1, 3, 2, 1, 4, 2]), vec![3, 1, 2, 4]);

        let mut tr = SlotTracker::new(10, 3, TieredSlotPolicy { gpu_only: true, ..Default::default() });
        // 7 unique cold experts across 3 slots -> 3 waves, exact stats without double counting.
        let sched = tr.plan_waves(&[0, 1, 2, 0, 3, 4, 2, 5, 6], &[], DEFAULT_PREFETCH_LEAD_TICKS);
        assert_eq!(sched.waves.len(), 3);
        assert!(sched.prefetched.is_empty());

        let mut seen = Vec::new();
        for w in &sched.waves {
            assert!(w.active_resident.len() + w.load.len() <= 3);
            for &(e, _) in w.active_resident.iter().chain(&w.load) {
                seen.push(e);
            }
        }
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2, 3, 4, 5, 6]);

        let s1 = tr.stats();
        assert_eq!(s1.hits, 0);
        assert_eq!(s1.misses, 7);
        assert_eq!(s1.evictions, 4);
        assert_eq!(s1.prefetches, 0);
        assert_eq!(s1.hit_rate, 0.0);

        // Next step: experts 4, 5, 6 are resident; request [5, 6, 7, 8, 9] -> 2 hits, 3 misses, 2 waves.
        let sched2 = tr.plan_waves(&[5, 6, 7, 8, 9], &[], DEFAULT_PREFETCH_LEAD_TICKS);
        assert_eq!(sched2.waves.len(), 2);
        assert_eq!(sched2.waves[0].active_resident.len(), 2);
        assert_eq!(sched2.waves[0].load.len(), 1);
        assert_eq!(sched2.waves[1].load.len(), 2);

        let s2 = tr.stats();
        assert_eq!(s2.hits, 2);
        assert_eq!(s2.misses, 10);
        assert!((s2.hit_rate - 2.0 / 12.0).abs() < 1e-12);

        // Single-wave step with lookahead prefetch into an unprotected cold slot.
        let mut tr_pre = SlotTracker::new(6, 3, TieredSlotPolicy { gpu_only: true, ..Default::default() });
        let p = tr_pre.plan_waves(&[0, 1], &[2], DEFAULT_PREFETCH_LEAD_TICKS);
        assert_eq!(p.waves.len(), 1);
        assert_eq!(p.prefetched.len(), 1);
        assert_eq!(p.prefetched[0].0, 2);
        let sp = tr_pre.stats();
        assert_eq!(sp.as_tuple(), (0, 2, 0, 1, 0.0));
        assert!(tr_pre.resident_slot(2).is_some());

        // Zero-slot tracker must terminate cleanly instead of looping forever.
        let mut tr_zero = SlotTracker::new(4, 0, TieredSlotPolicy { gpu_only: true, ..Default::default() });
        let pz = tr_zero.plan_waves(&[0, 1], &[], DEFAULT_PREFETCH_LEAD_TICKS);
        assert_eq!(pz.waves.len(), 1);
        assert_eq!(pz.waves[0].deferred_wave, vec![0, 1]);
    }

    #[test]
    fn stage_report_and_wave_helpers() {
        let resident = StageReport { resident: true, wave: SlotPlan::empty(), prefetched: Vec::new() };
        assert!(resident.is_noop());
        assert!(!resident.needs_more_waves());

        let tiered_more = StageReport {
            resident: false,
            wave: SlotPlan {
                load: vec![(0, 0)],
                active_resident: Vec::new(),
                cpu_fallback: Vec::new(),
                deferred_wave: vec![1],
            },
            prefetched: Vec::new(),
        };
        assert!(!tiered_more.is_noop());
        assert!(tiered_more.needs_more_waves());
    }
}
