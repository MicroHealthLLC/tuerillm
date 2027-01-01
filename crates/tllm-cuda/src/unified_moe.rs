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
use cudarc::driver::{sys as cu, CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};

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

    /// Allocate a zero-initialized page-locked host buffer (falls back to `Vec<u8>` without CUDA).
    pub fn zeros(len: usize) -> Self {
        if len == 0 {
            return Self { ptr: std::ptr::null_mut(), len: 0, pinned: false, fallback: Vec::new() };
        }
        if crate::driver_present() {
            let mut raw: *mut c_void = std::ptr::null_mut();
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host alloc/free
            let rc = unsafe { cu::cuMemHostAlloc(&mut raw, len, cu::CU_MEMHOSTALLOC_PORTABLE) };
            if rc == cu::CUresult::CUDA_SUCCESS && !raw.is_null() {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — zero-initialize CUDA pinned host buffer
                unsafe { std::ptr::write_bytes(raw as *mut u8, 0, len) };
                return Self { ptr: raw as *mut u8, len, pinned: true, fallback: Vec::new() };
            }
        }
        let mut fallback = vec![0u8; len];
        let ptr = fallback.as_mut_ptr();
        Self { ptr, len, pinned: false, fallback }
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
    pub fn slice_mut(&mut self, off: usize, size: usize) -> &mut [u8] {
        assert!(off + size <= self.len);
        if self.pinned {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — bounds-checked mutable pinned host view
            unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off), size) }
        } else {
            &mut self.fallback[off..off + size]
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
        #[cfg(target_os = "macos")]
        let direct_enabled = if use_direct { Self::disable_macos_cache_and_readahead(&file) } else { false };
        #[cfg(not(target_os = "macos"))]
        let direct_enabled = direct_file.is_some();
        Ok(Self { path: path_buf, base_offset, len, file, direct_file, direct_enabled, align })
    }

    #[cfg(target_os = "macos")]
    fn disable_macos_cache_and_readahead(file: &File) -> bool {
        use std::ffi::c_int;
        use std::os::fd::AsRawFd;
        const F_RDAHEAD: c_int = 45;
        const F_NOCACHE: c_int = 48;
        extern "C" {
            fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        }
        let fd = file.as_raw_fd();
        // SAFETY: plain fcntl flags on our open read-only file descriptor.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — macOS F_NOCACHE / F_RDAHEAD hint
        let nocache_ok = unsafe { fcntl(fd, F_NOCACHE, 1 as c_int) } == 0;
        // SAFETY: plain fcntl flag on our open read-only file descriptor.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — macOS F_NOCACHE / F_RDAHEAD hint
        let _ = unsafe { fcntl(fd, F_RDAHEAD, 0 as c_int) };
        nocache_ok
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

    /// Read multiple `(off, dst)` slices from this plane in a single batched Linux `io_uring`
    /// submission (high NVMe queue depth), honoring `O_DIRECT` when enabled and falling back
    /// cleanly to buffered `FileExt::read_exact_at` when `io_uring` or direct I/O is unavailable.
    pub fn read_batch_into(&self, reqs: &mut [(usize, &mut [u8])]) -> Result<()> {
        if reqs.is_empty() {
            return Ok(());
        }
        let mut refs: Vec<(&NvmePlane, usize, &mut [u8])> =
            reqs.iter_mut().map(|(off, dst)| (self, *off, &mut **dst)).collect();
        Self::read_batch_planes_into(&mut refs)
    }

    /// Submit scattered reads across one or more [`NvmePlane`] handles in a single Linux
    /// `io_uring` batch (e.g. `(p0, p1, p2)` for a cold expert load at QD=3).
    /// Falls back transparently to `FileExt::read_exact_at` if `io_uring` is unavailable.
    pub fn read_batch_planes_into(reqs: &mut [(&NvmePlane, usize, &mut [u8])]) -> Result<()> {
        if reqs.is_empty() {
            return Ok(());
        }
        let mut file_offs = Vec::with_capacity(reqs.len());
        for (plane, off, dst) in reqs.iter() {
            let end = off.checked_add(dst.len()).ok_or_else(|| anyhow::anyhow!("NvmePlane: read range overflow"))?;
            if end > plane.len {
                bail!(
                    "NvmePlane: read [{off}, {end}) out of bounds for plane len {} ({})",
                    plane.len,
                    plane.path.display()
                );
            }
            let file_off = plane
                .base_offset
                .checked_add(*off as u64)
                .ok_or_else(|| anyhow::anyhow!("NvmePlane: file offset overflow"))?;
            file_offs.push(file_off);
        }
        Self::read_batch_impl(reqs, &file_offs)
    }

    #[cfg(unix)]
    fn read_batch_impl(reqs: &mut [(&NvmePlane, usize, &mut [u8])], file_offs: &[u64]) -> Result<()> {
        use std::os::fd::AsRawFd;

        enum Plan {
            Empty,
            DirectZeroCopy { fd: i32, file_off: u64 },
            DirectBounced { fd: i32, aligned_off: u64, head: usize, bounce_idx: usize },
            Buffered { fd: i32, file_off: u64 },
        }

        let mut plans = Vec::with_capacity(reqs.len());
        let mut bounces: Vec<AlignedBuf> = Vec::new();
        for (i, (plane, _off, dst)) in reqs.iter().enumerate() {
            if dst.is_empty() {
                plans.push(Plan::Empty);
                continue;
            }
            let file_off = file_offs[i];
            if let Some(ref df) = plane.direct_file {
                let align_u64 = plane.align as u64;
                let dst_aligned = (dst.as_ptr() as usize).is_multiple_of(plane.align);
                let off_aligned = file_off.is_multiple_of(align_u64);
                let len_aligned = dst.len().is_multiple_of(plane.align);
                if dst_aligned && off_aligned && len_aligned {
                    plans.push(Plan::DirectZeroCopy { fd: df.as_raw_fd(), file_off });
                    continue;
                }
                if let Some(al) = direct_align_range(file_off, dst.len(), plane.align) {
                    if let Ok(scratch) = AlignedBuf::new(al.aligned_len, plane.align) {
                        let bounce_idx = bounces.len();
                        bounces.push(scratch);
                        plans.push(Plan::DirectBounced {
                            fd: df.as_raw_fd(),
                            aligned_off: al.aligned_off,
                            head: al.head,
                            bounce_idx,
                        });
                        continue;
                    }
                }
            }
            plans.push(Plan::Buffered { fd: plane.file.as_raw_fd(), file_off });
        }

        // Build `ReadOp` list borrowing either caller buffers or aligned bounce buffers.
        let mut bounce_slices: Vec<&mut [u8]> = bounces.iter_mut().map(AlignedBuf::as_mut_slice).collect();
        let mut bounce_opts: Vec<Option<&mut [u8]>> = bounce_slices.iter_mut().map(|s| Some(&mut **s)).collect();
        let mut op_to_req = Vec::with_capacity(reqs.len());
        let mut ops: Vec<crate::io_uring::ReadOp<'_>> = Vec::with_capacity(reqs.len());

        // Use raw indices carefully: split borrows so `reqs` and `bounces` remain disjoint.
        for (i, ((_plane, _off, dst), plan)) in reqs.iter_mut().zip(plans.iter()).enumerate() {
            match *plan {
                Plan::Empty => {}
                Plan::DirectZeroCopy { fd, file_off } | Plan::Buffered { fd, file_off } => {
                    op_to_req.push(i);
                    ops.push(crate::io_uring::ReadOp { fd, offset: file_off, dst });
                }
                Plan::DirectBounced { fd, aligned_off, bounce_idx, .. } => {
                    let b = bounce_opts[bounce_idx].take().expect("unique bounce slot");
                    op_to_req.push(i);
                    ops.push(crate::io_uring::ReadOp { fd, offset: aligned_off, dst: b });
                }
            }
        }

        let uring_res =
            if ops.is_empty() { Some(Ok(Vec::new())) } else { crate::io_uring::try_read_batch_results(&mut ops) };
        drop(ops);
        drop(bounce_opts);
        drop(bounce_slices);

        if let Some(Ok(results)) = uring_res {
            let mut failed_reqs = Vec::new();
            for (op_idx, res) in results.into_iter().enumerate() {
                let req_idx = op_to_req[op_idx];
                match (&plans[req_idx], res) {
                    (Plan::DirectBounced { head, bounce_idx, .. }, Ok(())) => {
                        let (_, _, ref mut dst) = reqs[req_idx];
                        let buf = bounces[*bounce_idx].as_mut_slice();
                        dst.copy_from_slice(&buf[*head..*head + dst.len()]);
                    }
                    (_, Ok(())) => {}
                    (_, Err(_)) => failed_reqs.push(req_idx),
                }
            }
            for req_idx in failed_reqs {
                let (plane, _off, ref mut dst) = reqs[req_idx];
                plane.read_exact_at_impl(file_offs[req_idx], dst)?;
            }
            return Ok(());
        }

        // `io_uring` unavailable or ring error: fall back cleanly to `read_exact_at`.
        for (i, (plane, _off, dst)) in reqs.iter_mut().enumerate() {
            if !dst.is_empty() {
                plane.read_exact_at_impl(file_offs[i], dst)?;
            }
        }
        Ok(())
    }

    #[cfg(not(unix))]
    fn read_batch_impl(_reqs: &mut [(&NvmePlane, usize, &mut [u8])], _file_offs: &[u64]) -> Result<()> {
        bail!("NvmePlane: positional reads require a Unix target")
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

/// Host-side backing store for one canonical `(p0, p1, p2)` expert plane in [`TieredI8Matrix`].
///
/// Unifies Tier 2 (page-locked host RAM) and Tier 3 (`O_DIRECT` NVMe/SSD streaming) behind the
/// exact same zero-repack byte layout.
pub enum HostBacking {
    /// Page-locked host RAM (`cuMemHostAlloc`, with `Vec<u8>` fallback when no CUDA driver is present).
    Pinned(PinnedPlane),
    /// Direct file/NVMe-backed streaming reader with optional Linux `O_DIRECT`.
    Nvme(NvmePlane),
}

impl HostBacking {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Pinned(p) => p.len(),
            Self::Nvme(n) => n.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_nvme(&self) -> bool {
        matches!(self, Self::Nvme(_))
    }

    #[inline]
    pub fn is_pinned(&self) -> bool {
        matches!(self, Self::Pinned(p) if p.is_pinned())
    }

    #[inline]
    pub fn is_direct(&self) -> bool {
        matches!(self, Self::Nvme(n) if n.is_direct())
    }

    /// Read `dst.len()` bytes starting at logical plane offset `off` into `dst`.
    pub fn read_slice_into(&self, off: usize, dst: &mut [u8]) -> Result<()> {
        match self {
            Self::Pinned(p) => {
                let end = off
                    .checked_add(dst.len())
                    .ok_or_else(|| anyhow::anyhow!("HostBacking::Pinned: read range overflow"))?;
                if end > p.len() {
                    bail!("HostBacking::Pinned: read [{off}, {end}) out of bounds for plane len {}", p.len());
                }
                dst.copy_from_slice(p.slice(off, dst.len()));
                Ok(())
            }
            Self::Nvme(n) => n.read_slice_into(off, dst),
        }
    }

    /// Read `size` bytes starting at logical plane offset `off` into a new `Vec<u8>`.
    pub fn read_slice(&self, off: usize, size: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; size];
        self.read_slice_into(off, &mut buf)?;
        Ok(buf)
    }
}

/// Byte offsets and lengths of canonical `(p0, p1, p2)` planes packed into one aligned file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneFileLayout {
    pub p0_off: u64,
    pub p0_len: usize,
    pub p1_off: u64,
    pub p1_len: usize,
    pub p2_off: u64,
    pub p2_len: usize,
    pub align: usize,
}

/// Write canonical `(p0, p1, p2)` expert bytes into a single file with each plane padded and
/// aligned to `align` bytes (power of two) for zero-repack `O_DIRECT` [`NvmePlane`] streaming.
pub fn write_aligned_plane_file(
    path: impl AsRef<Path>,
    p0: &[u8],
    p1: &[u8],
    p2: Option<&[u8]>,
    align: usize,
) -> Result<PlaneFileLayout> {
    use std::io::{BufWriter, Write};

    if align == 0 || !align.is_power_of_two() {
        bail!("write_aligned_plane_file: alignment must be a non-zero power of two, got {align}");
    }
    let path_ref = path.as_ref();
    let file = File::create(path_ref)
        .with_context(|| format!("write_aligned_plane_file: failed to create {}", path_ref.display()))?;
    let mut w = BufWriter::new(file);
    let zeros = vec![0u8; align.min(64 * 1024)];
    let mut write_padded = |bytes: &[u8]| -> Result<u64> {
        w.write_all(bytes)?;
        let rem = bytes.len() % align;
        let pad = if rem == 0 { 0 } else { align - rem };
        let mut left = pad;
        while left > 0 {
            let chunk = left.min(zeros.len());
            w.write_all(&zeros[..chunk])?;
            left -= chunk;
        }
        Ok((bytes.len() + pad) as u64)
    };

    let p0_off = 0u64;
    let p0_len = p0.len();
    let p1_off = p0_off + write_padded(p0)?;
    let p1_len = p1.len();
    let p2_off = p1_off + write_padded(p1)?;
    let p2_len = match p2 {
        Some(bytes) => {
            let _ = write_padded(bytes)?;
            bytes.len()
        }
        None => 0,
    };
    w.flush().with_context(|| format!("write_aligned_plane_file: flush failed for {}", path_ref.display()))?;
    Ok(PlaneFileLayout { p0_off, p0_len, p1_off, p1_len, p2_off, p2_len, align })
}

/// Open `(p0, p1, p2)` [`NvmePlane`] handles from a file written with [`write_aligned_plane_file`].
pub fn open_aligned_plane_file(
    path: impl AsRef<Path>,
    layout: &PlaneFileLayout,
    use_direct: bool,
) -> Result<(NvmePlane, NvmePlane, Option<NvmePlane>)> {
    let path_ref = path.as_ref();
    let p0 = NvmePlane::open_with_align(path_ref, layout.p0_off, layout.p0_len, use_direct, layout.align)?;
    let p1 = NvmePlane::open_with_align(path_ref, layout.p1_off, layout.p1_len, use_direct, layout.align)?;
    let p2 = if layout.p2_len > 0 {
        Some(NvmePlane::open_with_align(path_ref, layout.p2_off, layout.p2_len, use_direct, layout.align)?)
    } else {
        None
    };
    Ok((p0, p1, p2))
}

/// Reusable single-expert pinned staging buffer used when streaming from [`HostBacking::Nvme`].
struct NvmeStaging {
    p0: PinnedPlane,
    p1: PinnedPlane,
    p2: Option<PinnedPlane>,
}

fn validate_h2d_copy_bounds(
    off: usize,
    len: usize,
    src_len: usize,
    dst_base: u64,
    dst_off: usize,
    dst_total_len: usize,
) -> Result<Option<u64>> {
    if len == 0 {
        return Ok(None);
    }
    let end = off.checked_add(len).ok_or_else(|| anyhow::anyhow!("h2d_copy_pinned_async: src range overflow"))?;
    if end > src_len {
        bail!("h2d_copy_pinned_async: src range {off}..{end} out of bounds (len={src_len})");
    }
    let dst_end =
        dst_off.checked_add(len).ok_or_else(|| anyhow::anyhow!("h2d_copy_pinned_async: dst range overflow"))?;
    if dst_end > dst_total_len {
        bail!("h2d_copy_pinned_async: dst range {dst_off}..{dst_end} out of bounds (len={dst_total_len})");
    }
    let dst_addr = dst_base
        .checked_add(dst_off as u64)
        .ok_or_else(|| anyhow::anyhow!("h2d_copy_pinned_async: device ptr overflow"))?;
    Ok(Some(dst_addr))
}

fn h2d_copy_pinned_async(
    h2d: &Arc<CudaStream>,
    src: &PinnedPlane,
    off: usize,
    len: usize,
    dst_base: u64,
    dst_off: usize,
    dst_total_len: usize,
) -> Result<()> {
    let Some(dst_addr) = validate_h2d_copy_bounds(off, len, src.len(), dst_base, dst_off, dst_total_len)? else {
        return Ok(());
    };
    h2d.context().bind_to_thread()?;
    let bytes = src.slice(off, len);
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — bounds-checked cuMemcpyHtoDAsync_v2 from PinnedPlane to VRAM on async H2D stream
    let rc = unsafe { cu::cuMemcpyHtoDAsync_v2(dst_addr, bytes.as_ptr() as *const c_void, len, h2d.cu_stream()) };
    if rc != cu::CUresult::CUDA_SUCCESS {
        bail!("cuMemcpyHtoDAsync_v2 failed: {rc:?} (len={len}, dst=0x{dst_addr:x})");
    }
    Ok(())
}

fn copy_u64_table_to_pinned(src: &[u64], dst: &mut PinnedPlane) -> Result<()> {
    let nbytes = src
        .len()
        .checked_mul(std::mem::size_of::<u64>())
        .ok_or_else(|| anyhow::anyhow!("copy_u64_table_to_pinned: byte length overflow"))?;
    if nbytes > dst.len() {
        bail!("copy_u64_table_to_pinned: src bytes {nbytes} > pinned dst len {}", dst.len());
    }
    if nbytes == 0 {
        return Ok(());
    }
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — copy initialized u64 slice into bounds-checked PinnedPlane
    let src_bytes = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, nbytes) };
    dst.slice_mut(0, nbytes).copy_from_slice(src_bytes);
    Ok(())
}

fn stage_plane_async(
    h2d: &Arc<CudaStream>,
    src: &HostBacking,
    staging: Option<&mut PinnedPlane>,
    off: usize,
    len: usize,
    dst_base: u64,
    dst_off: usize,
    dst_total_len: usize,
) -> Result<bool> {
    match src {
        HostBacking::Pinned(p) => {
            h2d_copy_pinned_async(h2d, p, off, len, dst_base, dst_off, dst_total_len)?;
            Ok(false)
        }
        HostBacking::Nvme(n) => {
            if len == 0 {
                return Ok(false);
            }
            let st = staging
                .ok_or_else(|| anyhow::anyhow!("TieredI8Matrix: missing pinned staging buffer for NVMe plane"))?;
            n.read_slice_into(off, st.slice_mut(0, len))?;
            h2d_copy_pinned_async(h2d, st, 0, len, dst_base, dst_off, dst_total_len)?;
            Ok(true)
        }
    }
}

struct TieredSyncState {
    tbl_p0_pinned: [PinnedPlane; 2],
    tbl_p1_pinned: [PinnedPlane; 2],
    tbl_p2_pinned: Option<[PinnedPlane; 2]>,
    h2d_events: [Option<CudaEvent>; 2],
}

impl TieredSyncState {
    fn new(ctx: &Arc<CudaContext>, n_experts: usize, has_p2: bool) -> Result<Self> {
        let tbl_bytes = n_experts
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or_else(|| anyhow::anyhow!("TieredI8Matrix: pointer table size overflow"))?;
        Ok(Self {
            tbl_p0_pinned: [PinnedPlane::zeros(tbl_bytes), PinnedPlane::zeros(tbl_bytes)],
            tbl_p1_pinned: [PinnedPlane::zeros(tbl_bytes), PinnedPlane::zeros(tbl_bytes)],
            tbl_p2_pinned: has_p2.then(|| [PinnedPlane::zeros(tbl_bytes), PinnedPlane::zeros(tbl_bytes)]),
            h2d_events: [ctx.new_event(None).ok(), ctx.new_event(None).ok()],
        })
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

/// Tiered `(p0, p1, p2)` backing for one MoE matrix (pinned host RAM or `O_DIRECT` NVMe SSD
/// + bounded VRAM slot arena).
pub struct TieredI8Matrix {
    pub kind: I8tcKind,
    pub n_in: usize,
    pub n_out: usize,
    pub n_experts: usize,
    /// Global expert range `[e_lo, e_hi)` backed by the host planes (`0..n_experts` when unsharded).
    pub e_lo: usize,
    pub e_hi: usize,
    pub b0: usize,
    pub b1: usize,
    pub b2: usize,
    host_p0: HostBacking,
    host_p1: HostBacking,
    host_p2: Option<HostBacking>,
    nvme_stage: Option<NvmeStaging>,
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
    /// Double-buffered pinned mirrors of `p{0,1,2}_host_tbl` for true async pointer-table DMA.
    tbl_p0_pinned: [PinnedPlane; 2],
    tbl_p1_pinned: [PinnedPlane; 2],
    tbl_p2_pinned: Option<[PinnedPlane; 2]>,
    tbl_ring_idx: usize,
    tbl_slot_used: [bool; 2],
    h2d_events: [Option<CudaEvent>; 2],
    last_h2d_ev_idx: std::sync::atomic::AtomicUsize,
    h2d_pending: std::sync::atomic::AtomicBool,
}

impl TieredI8Matrix {
    /// True iff any backing plane streams from NVMe/SSD rather than pinned host RAM.
    #[inline]
    pub fn is_nvme(&self) -> bool {
        self.host_p0.is_nvme() || self.host_p1.is_nvme() || self.host_p2.as_ref().is_some_and(HostBacking::is_nvme)
    }

    /// Number of local experts backed by this matrix's host planes (`e_hi - e_lo`).
    #[inline]
    pub fn n_local(&self) -> usize {
        self.e_hi - self.e_lo
    }

    /// Validate that global expert id `eid` lies in `[e_lo, e_hi)` and return its byte offset
    /// inside a sharded host plane with per-expert stride `plane_bytes`.
    #[inline]
    pub fn shard_plane_offset(e_lo: usize, e_hi: usize, eid: usize, plane_bytes: usize) -> Result<usize> {
        if eid < e_lo || eid >= e_hi {
            bail!("TieredI8Matrix: expert id {eid} out of local shard range {e_lo}..{e_hi}");
        }
        (eid - e_lo)
            .checked_mul(plane_bytes)
            .ok_or_else(|| anyhow::anyhow!("TieredI8Matrix: shard offset overflow for eid={eid}"))
    }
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
        let sync = TieredSyncState::new(ctx, n_experts, b2 > 0)?;
        Ok(Self::Tiered(TieredI8Matrix {
            kind,
            n_in,
            n_out,
            n_experts,
            e_lo: 0,
            e_hi: n_experts,
            b0,
            b1,
            b2,
            host_p0: HostBacking::Pinned(PinnedPlane::from_bytes(raw_p0)),
            host_p1: HostBacking::Pinned(PinnedPlane::from_bytes(raw_p1)),
            host_p2: raw_p2.map(|b| HostBacking::Pinned(PinnedPlane::from_bytes(b))),
            nvme_stage: None,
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
            tbl_p0_pinned: sync.tbl_p0_pinned,
            tbl_p1_pinned: sync.tbl_p1_pinned,
            tbl_p2_pinned: sync.tbl_p2_pinned,
            tbl_ring_idx: 0,
            tbl_slot_used: [false; 2],
            h2d_events: sync.h2d_events,
            last_h2d_ev_idx: std::sync::atomic::AtomicUsize::new(0),
            h2d_pending: std::sync::atomic::AtomicBool::new(false),
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_sharded_range_and_lens(
        n_experts: usize,
        e_lo: usize,
        e_hi: usize,
        b0: usize,
        b1: usize,
        b2: usize,
        p0_len: usize,
        p1_len: usize,
        p2_len: Option<usize>,
    ) -> Result<()> {
        if e_lo >= e_hi || e_hi > n_experts {
            bail!("UnifiedI8Matrix::from_tiered_pinned_sharded: bad expert range {e_lo}..{e_hi} of {n_experts}");
        }
        let n_local = e_hi - e_lo;
        let need0 =
            n_local.checked_mul(b0).ok_or_else(|| anyhow::anyhow!("from_tiered_pinned_sharded: p0 size overflow"))?;
        let need1 =
            n_local.checked_mul(b1).ok_or_else(|| anyhow::anyhow!("from_tiered_pinned_sharded: p1 size overflow"))?;
        if p0_len != need0 {
            bail!("UnifiedI8Matrix::from_tiered_pinned_sharded: p0 len {p0_len} != n_local*b0 {need0}");
        }
        if p1_len != need1 {
            bail!("UnifiedI8Matrix::from_tiered_pinned_sharded: p1 len {p1_len} != n_local*b1 {need1}");
        }
        if b2 > 0 {
            let need2 = n_local
                .checked_mul(b2)
                .ok_or_else(|| anyhow::anyhow!("from_tiered_pinned_sharded: p2 size overflow"))?;
            let Some(len2) = p2_len else {
                bail!("UnifiedI8Matrix::from_tiered_pinned_sharded: b2={b2} requires Some(p2)");
            };
            if len2 != need2 {
                bail!("UnifiedI8Matrix::from_tiered_pinned_sharded: p2 len {len2} != n_local*b2 {need2}");
            }
        } else if let Some(len2) = p2_len {
            if len2 != 0 {
                bail!("UnifiedI8Matrix::from_tiered_pinned_sharded: b2=0 requires None or empty p2");
            }
        }
        Ok(())
    }

    /// Build a zero-repack, zero-copy tiered matrix backed by pre-allocated page-locked host
    /// planes holding **only** local experts `[e_lo, e_hi)`.
    ///
    /// Each plane must have exact length `(e_hi - e_lo) * b{0,1,2}` so EP/TP ranks avoid allocating
    /// unused foreign expert storage or making a duplicate `cuMemHostAlloc` copy. Device pointer
    /// tables (`p{0,1,2}_ptrs`) keep length `n_experts` and are indexed by global expert id;
    /// foreign ranks remain `0`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_tiered_pinned_sharded(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        kind: I8tcKind,
        n_in: usize,
        n_out: usize,
        n_experts: usize,
        e_lo: usize,
        e_hi: usize,
        n_slots: usize,
        p0: PinnedPlane,
        p1: PinnedPlane,
        p2: Option<PinnedPlane>,
        b0: usize,
        b1: usize,
        b2: usize,
    ) -> Result<Self> {
        Self::validate_sharded_range_and_lens(
            n_experts,
            e_lo,
            e_hi,
            b0,
            b1,
            b2,
            p0.len(),
            p1.len(),
            p2.as_ref().map(PinnedPlane::len),
        )?;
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
        let sync = TieredSyncState::new(ctx, n_experts, b2 > 0)?;
        Ok(Self::Tiered(TieredI8Matrix {
            kind,
            n_in,
            n_out,
            n_experts,
            e_lo,
            e_hi,
            b0,
            b1,
            b2,
            host_p0: HostBacking::Pinned(p0),
            host_p1: HostBacking::Pinned(p1),
            host_p2: if b2 > 0 { p2.map(HostBacking::Pinned) } else { None },
            nvme_stage: None,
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
            tbl_p0_pinned: sync.tbl_p0_pinned,
            tbl_p1_pinned: sync.tbl_p1_pinned,
            tbl_p2_pinned: sync.tbl_p2_pinned,
            tbl_ring_idx: 0,
            tbl_slot_used: [false; 2],
            h2d_events: sync.h2d_events,
            last_h2d_ev_idx: std::sync::atomic::AtomicUsize::new(0),
            h2d_pending: std::sync::atomic::AtomicBool::new(false),
        }))
    }

    /// Build a zero-repack tiered matrix backed by NVMe/SSD [`NvmePlane`] files (`O_DIRECT` with
    /// automatic bounce-buffer and buffered fallback) and `n_slots` reusable VRAM slots.
    ///
    /// Exact `(p0, p1, p2)` bytes are streamed from SSD into a reusable single-expert pinned
    /// staging buffer and DMA'd straight into VRAM slots with zero repack.
    #[allow(clippy::too_many_arguments)]
    pub fn from_nvme_planes(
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
        p0: NvmePlane,
        p1: NvmePlane,
        p2: Option<NvmePlane>,
    ) -> Result<Self> {
        let need0 = n_experts.checked_mul(b0).ok_or_else(|| anyhow::anyhow!("from_nvme_planes: p0 size overflow"))?;
        let need1 = n_experts.checked_mul(b1).ok_or_else(|| anyhow::anyhow!("from_nvme_planes: p1 size overflow"))?;
        if p0.len() < need0 {
            bail!("UnifiedI8Matrix::from_nvme_planes: p0 len {} < n_experts*b0 {}", p0.len(), need0);
        }
        if p1.len() < need1 {
            bail!("UnifiedI8Matrix::from_nvme_planes: p1 len {} < n_experts*b1 {}", p1.len(), need1);
        }
        if b2 > 0 {
            let need2 =
                n_experts.checked_mul(b2).ok_or_else(|| anyhow::anyhow!("from_nvme_planes: p2 size overflow"))?;
            let Some(ref plane2) = p2 else {
                bail!("UnifiedI8Matrix::from_nvme_planes: b2={b2} requires Some(p2)");
            };
            if plane2.len() < need2 {
                bail!("UnifiedI8Matrix::from_nvme_planes: p2 len {} < n_experts*b2 {}", plane2.len(), need2);
            }
        }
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
        let nvme_stage = Some(NvmeStaging {
            p0: PinnedPlane::zeros(b0),
            p1: PinnedPlane::zeros(b1),
            p2: (b2 > 0).then(|| PinnedPlane::zeros(b2)),
        });
        let sync = TieredSyncState::new(ctx, n_experts, b2 > 0)?;
        Ok(Self::Tiered(TieredI8Matrix {
            kind,
            n_in,
            n_out,
            n_experts,
            e_lo: 0,
            e_hi: n_experts,
            b0,
            b1,
            b2,
            host_p0: HostBacking::Nvme(p0),
            host_p1: HostBacking::Nvme(p1),
            host_p2: if b2 > 0 { p2.map(HostBacking::Nvme) } else { None },
            nvme_stage,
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
            tbl_p0_pinned: sync.tbl_p0_pinned,
            tbl_p1_pinned: sync.tbl_p1_pinned,
            tbl_p2_pinned: sync.tbl_p2_pinned,
            tbl_ring_idx: 0,
            tbl_slot_used: [false; 2],
            h2d_events: sync.h2d_events,
            last_h2d_ev_idx: std::sync::atomic::AtomicUsize::new(0),
            h2d_pending: std::sync::atomic::AtomicBool::new(false),
        }))
    }

    /// True iff this matrix streams `(p0, p1, p2)` bytes from NVMe/SSD rather than VRAM or pinned RAM.
    #[inline]
    pub fn is_nvme(&self) -> bool {
        matches!(self, Self::Tiered(t) if t.is_nvme())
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

    /// Enqueue `(eid, slot)` H2D transfers and pointer-table uploads onto `t.h2d` without
    /// blocking the CPU or the `compute` stream.
    ///
    /// Returns `Ok(true)` iff any H2D work was queued and [`Self::wait_loads`] must fence
    /// `compute` before launching kernels that read the newly staged experts.
    /// - **`Resident`**: instant no-op returning `Ok(false)`.
    /// - **`Tiered` (`Pinned`)**: batches all `(eid, slot)` plane transfers and double-buffered
    ///   pinned pointer-table uploads on `t.h2d` via `cuMemcpyHtoDAsync_v2`, then records a single
    ///   completion event.
    /// - **`Tiered` (`Nvme`)**: reads the exact expert plane slice via [`NvmePlane::read_slice_into`]
    ///   into a reusable single-expert pinned staging buffer and DMAs it H2D on the async stream
    ///   (syncing `t.h2d` only before reusing the staging buffer across multiple loads).
    pub fn stage_loads_async(&mut self, compute: &Arc<CudaStream>, loads: &[(usize, usize)]) -> Result<bool> {
        let Self::Tiered(t) = self else {
            return Ok(false);
        };
        if loads.is_empty() || !loads.iter().any(|&(eid, _)| eid < t.n_experts) {
            return Ok(false);
        }
        let ring_idx = t.tbl_ring_idx;
        if t.tbl_slot_used[ring_idx] {
            if let Some(ref ev) = t.h2d_events[ring_idx] {
                if !ev.is_complete() {
                    ev.synchronize()?;
                }
            } else {
                t.h2d.synchronize()?;
            }
        }
        let _ = compute;
        let (n_experts, e_lo, e_hi, b0, b1, b2) = (t.n_experts, t.e_lo, t.e_hi, t.b0, t.b1, t.b2);
        let dst_len0 = t.slot_p0.len();
        let dst_len1 = t.slot_p1.len();
        let dst_len2 = t.slot_p2.as_ref().map_or(0, CudaSlice::len);
        let (base0, _w0) = t.slot_p0.device_ptr_mut(&t.h2d);
        let (base1, _w1) = t.slot_p1.device_ptr_mut(&t.h2d);
        let w2_pair = t.slot_p2.as_mut().map(|p| p.device_ptr_mut(&t.h2d));
        let base2 = w2_pair.as_ref().map_or(0, |(ptr, _)| *ptr);

        let mut stage_dirty = false;
        let mut queued = false;
        for &(eid, slot) in loads {
            if eid >= n_experts {
                continue;
            }
            let off0 = TieredI8Matrix::shard_plane_offset(e_lo, e_hi, eid, b0)?;
            let off1 = TieredI8Matrix::shard_plane_offset(e_lo, e_hi, eid, b1)?;
            let off2 = if b2 > 0 { Some(TieredI8Matrix::shard_plane_offset(e_lo, e_hi, eid, b2)?) } else { None };
            let dst_off0 =
                slot.checked_mul(b0).ok_or_else(|| anyhow::anyhow!("stage_loads_async: slot*b0 overflow"))?;
            let dst_off1 =
                slot.checked_mul(b1).ok_or_else(|| anyhow::anyhow!("stage_loads_async: slot*b1 overflow"))?;
            let dst_off2 =
                slot.checked_mul(b2).ok_or_else(|| anyhow::anyhow!("stage_loads_async: slot*b2 overflow"))?;
            let p0_addr = base0
                .checked_add(dst_off0 as u64)
                .ok_or_else(|| anyhow::anyhow!("stage_loads_async: p0 device ptr overflow"))?;
            let p1_addr = base1
                .checked_add(dst_off1 as u64)
                .ok_or_else(|| anyhow::anyhow!("stage_loads_async: p1 device ptr overflow"))?;
            let p2_addr = base2
                .checked_add(dst_off2 as u64)
                .ok_or_else(|| anyhow::anyhow!("stage_loads_async: p2 device ptr overflow"))?;
            // Clear any previous owner of this slot so stale pointers are never dereferenced.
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
            if stage_dirty {
                t.h2d.synchronize()?;
            }
            // Fast path: when all present planes are NVMe-backed, submit p0/p1(/p2) reads
            // together in one high-QD `io_uring` batch before issuing async H2D DMAs.
            let nvme_batch_done = if let (HostBacking::Nvme(n0), HostBacking::Nvme(n1), Some(ref mut st)) =
                (&t.host_p0, &t.host_p1, t.nvme_stage.as_mut())
            {
                let has_nvme_p2 =
                    matches!((&t.host_p2, off2, st.p2.as_mut()), (Some(HostBacking::Nvme(_)), Some(_), Some(_)));
                let all_nvme = t.host_p2.is_none() || has_nvme_p2;
                if all_nvme {
                    let mut reqs: Vec<(&NvmePlane, usize, &mut [u8])> = Vec::with_capacity(3);
                    if b0 > 0 {
                        reqs.push((n0, off0, st.p0.slice_mut(0, b0)));
                    }
                    if b1 > 0 {
                        reqs.push((n1, off1, st.p1.slice_mut(0, b1)));
                    }
                    if let (Some(HostBacking::Nvme(n2)), Some(o2), Some(st2)) = (&t.host_p2, off2, &mut st.p2) {
                        if b2 > 0 {
                            reqs.push((n2, o2, st2.slice_mut(0, b2)));
                        }
                    }
                    NvmePlane::read_batch_planes_into(&mut reqs)?;
                    drop(reqs);
                    if b0 > 0 {
                        h2d_copy_pinned_async(&t.h2d, &st.p0, 0, b0, base0, dst_off0, dst_len0)?;
                    }
                    if b1 > 0 {
                        h2d_copy_pinned_async(&t.h2d, &st.p1, 0, b1, base1, dst_off1, dst_len1)?;
                    }
                    if let (Some(st2), Some(ref mut tbl2), Some(_)) = (st.p2.as_ref(), &mut t.p2_host_tbl, off2) {
                        if b2 > 0 {
                            h2d_copy_pinned_async(&t.h2d, st2, 0, b2, base2, dst_off2, dst_len2)?;
                        }
                        tbl2[eid] = p2_addr;
                    }
                    stage_dirty = b0 > 0 || b1 > 0 || (has_nvme_p2 && b2 > 0);
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !nvme_batch_done {
                let used_stage0 = stage_plane_async(
                    &t.h2d,
                    &t.host_p0,
                    t.nvme_stage.as_mut().map(|st| &mut st.p0),
                    off0,
                    b0,
                    base0,
                    dst_off0,
                    dst_len0,
                )?;
                let used_stage1 = stage_plane_async(
                    &t.h2d,
                    &t.host_p1,
                    t.nvme_stage.as_mut().map(|st| &mut st.p1),
                    off1,
                    b1,
                    base1,
                    dst_off1,
                    dst_len1,
                )?;
                let mut used_stage2 = false;
                if let (Some(hp2), Some(tbl2), Some(o2)) = (&t.host_p2, &mut t.p2_host_tbl, off2) {
                    used_stage2 = stage_plane_async(
                        &t.h2d,
                        hp2,
                        t.nvme_stage.as_mut().and_then(|st| st.p2.as_mut()),
                        o2,
                        b2,
                        base2,
                        dst_off2,
                        dst_len2,
                    )?;
                    tbl2[eid] = p2_addr;
                }
                stage_dirty = used_stage0 || used_stage1 || used_stage2;
            }
            queued = true;
            t.p0_host_tbl[eid] = p0_addr;
            t.p1_host_tbl[eid] = p1_addr;
        }
        drop(w2_pair);
        drop(_w1);
        drop(_w0);
        if !queued {
            return Ok(false);
        }

        // Upload pointer tables on `t.h2d` via double-buffered pinned mirrors so the entire
        // weight + pointer-table batch runs asynchronously strictly in stream order.
        copy_u64_table_to_pinned(&t.p0_host_tbl, &mut t.tbl_p0_pinned[ring_idx])?;
        copy_u64_table_to_pinned(&t.p1_host_tbl, &mut t.tbl_p1_pinned[ring_idx])?;
        let ptrs_bytes0 = t.p0_ptrs.num_bytes();
        let (ptrs_base0, _wp0) = t.p0_ptrs.device_ptr_mut(&t.h2d);
        h2d_copy_pinned_async(
            &t.h2d,
            &t.tbl_p0_pinned[ring_idx],
            0,
            t.tbl_p0_pinned[ring_idx].len(),
            ptrs_base0,
            0,
            ptrs_bytes0,
        )?;
        let ptrs_bytes1 = t.p1_ptrs.num_bytes();
        let (ptrs_base1, _wp1) = t.p1_ptrs.device_ptr_mut(&t.h2d);
        h2d_copy_pinned_async(
            &t.h2d,
            &t.tbl_p1_pinned[ring_idx],
            0,
            t.tbl_p1_pinned[ring_idx].len(),
            ptrs_base1,
            0,
            ptrs_bytes1,
        )?;
        if let (Some(tbl2), Some(pinned2), Some(d2)) = (&t.p2_host_tbl, &mut t.tbl_p2_pinned, &mut t.p2_ptrs) {
            copy_u64_table_to_pinned(tbl2, &mut pinned2[ring_idx])?;
            let ptrs_bytes2 = d2.num_bytes();
            let (ptrs_base2, _wp2) = d2.device_ptr_mut(&t.h2d);
            h2d_copy_pinned_async(&t.h2d, &pinned2[ring_idx], 0, pinned2[ring_idx].len(), ptrs_base2, 0, ptrs_bytes2)?;
        }
        drop(_wp1);
        drop(_wp0);

        if let Some(ref ev) = t.h2d_events[ring_idx] {
            ev.record(&t.h2d)?;
            t.tbl_slot_used[ring_idx] = true;
            t.last_h2d_ev_idx.store(ring_idx, std::sync::atomic::Ordering::Release);
            t.h2d_pending.store(true, std::sync::atomic::Ordering::Release);
        } else {
            t.h2d.synchronize()?;
            t.tbl_slot_used[ring_idx] = false;
            t.h2d_pending.store(false, std::sync::atomic::Ordering::Release);
        }
        t.tbl_ring_idx = 1 - ring_idx;
        Ok(true)
    }

    /// Ensure the `compute` stream waits on GPU (via CUDA event, without blocking the CPU) for
    /// any pending H2D batch queued by [`Self::stage_loads_async`].
    ///
    /// Falls back to `t.h2d.synchronize()` if no CUDA event was available.
    pub fn wait_loads(&self, compute: &Arc<CudaStream>) -> Result<()> {
        let Self::Tiered(t) = self else {
            return Ok(());
        };
        if !t.h2d_pending.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(());
        }
        let ev_idx = t.last_h2d_ev_idx.load(std::sync::atomic::Ordering::Acquire);
        if let Some(ref ev) = t.h2d_events[ev_idx] {
            compute.wait(ev)?;
        } else {
            t.h2d.synchronize()?;
        }
        t.h2d_pending.store(false, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// Stage `(eid, slot)` experts into VRAM over the dedicated async H2D stream and fence
    /// `compute` via a GPU event (no CPU block when CUDA events are available).
    /// - **`Resident`**: instant no-op.
    /// - **`Tiered` (`Pinned`)**: batched `cuMemcpyHtoDAsync_v2` transfers + async pinned pointer
    ///   table upload + GPU-side event wait.
    /// - **`Tiered` (`Nvme`)**: reads the exact expert plane slice via [`NvmePlane::read_slice_into`]
    ///   into a reusable single-expert pinned staging buffer and DMAs it H2D on the async stream.
    pub fn stage_loads(&mut self, compute: &Arc<CudaStream>, loads: &[(usize, usize)]) -> Result<()> {
        if self.stage_loads_async(compute, loads)? {
            self.wait_loads(compute)?;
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

    /// True iff at least one matrix streams `(p0, p1, p2)` bytes from NVMe/SSD.
    #[inline]
    pub fn is_nvme(&self) -> bool {
        self.gate.as_ref().is_some_and(UnifiedI8Matrix::is_nvme) || self.up.is_nvme() || self.down.is_nvme()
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

    /// Enqueue `(eid, slot)` H2D transfers for `gate`, `up`, and `down` asynchronously without
    /// blocking the CPU or `compute`. Returns `true` iff any matrix queued H2D work.
    pub fn stage_loads_async(&mut self, compute: &Arc<CudaStream>, loads: &[(usize, usize)]) -> Result<bool> {
        if self.is_resident() || loads.is_empty() {
            return Ok(false);
        }
        let mut any = false;
        if let Some(ref mut g) = self.gate {
            any |= g.stage_loads_async(compute, loads)?;
        }
        any |= self.up.stage_loads_async(compute, loads)?;
        any |= self.down.stage_loads_async(compute, loads)?;
        Ok(any)
    }

    /// Fence `compute` on GPU for any pending H2D transfers across `gate`, `up`, and `down`.
    pub fn wait_loads(&self, compute: &Arc<CudaStream>) -> Result<()> {
        if let Some(ref g) = self.gate {
            g.wait_loads(compute)?;
        }
        self.up.wait_loads(compute)?;
        self.down.wait_loads(compute)?;
        Ok(())
    }

    /// Plan and asynchronously stage lookahead-predicted experts into non-active slots on `t.h2d`
    /// without blocking the `compute` stream.
    ///
    /// Returns the number of experts queued for prefetching (`0` for resident layers, empty hints,
    /// or when all predicted experts are already resident / no evictable slot is available).
    pub fn prefetch_experts(
        &mut self,
        compute: &Arc<CudaStream>,
        predicted_eids: &[usize],
        lead_ticks: u64,
        active_now: &[usize],
    ) -> Result<usize> {
        if self.is_resident() || predicted_eids.is_empty() {
            return Ok(0);
        }
        let loads = self.tracker.plan_prefetch(predicted_eids, lead_ticks, active_now);
        if loads.is_empty() {
            return Ok(0);
        }
        let _ = self.stage_loads_async(compute, &loads)?;
        Ok(loads.len())
    }

    fn stage_matrices(&mut self, compute: &Arc<CudaStream>, loads: &[(usize, usize)]) -> Result<()> {
        if loads.is_empty() {
            return Ok(());
        }
        if self.stage_loads_async(compute, loads)? {
            self.wait_loads(compute)?;
        }
        Ok(())
    }

    /// Prepare this layer for execution:
    /// - **`Resident`**: instant no-op (no cache lookup, no decay, no DMA).
    /// - **`Tiered`**: decays frequencies, protects `predicted_next_eids` (falling back to
    ///   `self.prefetch_experts` when empty), stages Wave 1 misses over the async H2D stream,
    ///   and asynchronously prefetches non-active lookahead experts when the active set fits in a
    ///   single wave. When `active_unique > n_slots`, `report.wave.deferred_wave` lists the
    ///   remaining experts to be staged via [`Self::stage_deferred_wave`] (or drive automatically
    ///   via [`Self::run_waves`]).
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
        if wave.load.is_empty() {
            // Fence any prior async `prefetch_experts` before kernels read those slots.
            self.wait_loads(compute)?;
        } else {
            self.stage_matrices(compute, &wave.load)?;
        }

        let prefetched = if wave.deferred_wave.is_empty() && !hints.is_empty() {
            let loads = self.tracker.plan_prefetch(hints, self.prefetch_lead_ticks, &unique);
            let _ = self.stage_loads_async(compute, &loads)?;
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
    fn async_h2d_bounds_and_prefetch_helpers_are_safe() {
        // Zero-length H2D copy is always a safe no-op.
        assert_eq!(validate_h2d_copy_bounds(0, 0, 0, 0, 0, 0).unwrap(), None);
        assert_eq!(validate_h2d_copy_bounds(64, 32, 128, 0x1000, 16, 64).unwrap(), Some(0x1010));
        // Out-of-bounds and overflow conditions return Err instead of panicking.
        assert!(validate_h2d_copy_bounds(100, 32, 128, 0x1000, 0, 64).is_err());
        assert!(validate_h2d_copy_bounds(0, 32, 128, 0x1000, 48, 64).is_err());
        assert!(validate_h2d_copy_bounds(usize::MAX, 1, 128, 0x1000, 0, 64).is_err());
        assert!(validate_h2d_copy_bounds(0, 1, 128, 0x1000, usize::MAX, 64).is_err());
        assert!(validate_h2d_copy_bounds(0, 1, 128, u64::MAX, 1, 64).is_err());

        // Pinned pointer-table mirror copy: empty, round-trip, and short-dst rejection.
        let mut empty_dst = PinnedPlane::zeros(0);
        copy_u64_table_to_pinned(&[], &mut empty_dst).unwrap();
        assert!(copy_u64_table_to_pinned(&[1], &mut empty_dst).is_err());

        let tbl = [0u64, 0xDEAD_BEEF_0000_1234, 0xCAFE_BABE_5678_9ABC];
        let mut dst = PinnedPlane::zeros(tbl.len() * std::mem::size_of::<u64>());
        copy_u64_table_to_pinned(&tbl, &mut dst).unwrap();
        let raw = dst.slice(0, dst.len());
        for (i, &expected) in tbl.iter().enumerate() {
            let mut word = [0u8; 8];
            word.copy_from_slice(&raw[i * 8..(i + 1) * 8]);
            assert_eq!(u64::from_ne_bytes(word), expected);
        }

        // Empty / already-resident prefetch planning produces zero loads with no panics.
        let mut tr = SlotTracker::new(4, 2, TieredSlotPolicy { gpu_only: true, ..Default::default() });
        assert!(tr.plan_prefetch(&[], 4, &[]).is_empty());
        let initial = tr.plan_step(&[0, 1]);
        assert_eq!(initial.load.len(), 2);
        assert!(tr.plan_prefetch(&[0, 1], 4, &[0, 1]).is_empty());
        assert!(tr.plan_prefetch(&[2], 4, &[0, 1]).is_empty());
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

    #[test]
    fn host_backing_pinned_roundtrip_and_bounds() {
        let data: Vec<u8> = (0..1024).map(|i| ((i * 19 + 7) & 0xff) as u8).collect();
        let backing = HostBacking::Pinned(PinnedPlane::from_bytes(&data));
        assert!(!backing.is_nvme());
        assert!(!backing.is_direct());
        assert_eq!(backing.len(), data.len());
        assert!(!backing.is_empty());

        let got = backing.read_slice(123, 257).expect("pinned read_slice");
        assert_eq!(got, data[123..380]);

        let mut stage = PinnedPlane::zeros(64);
        assert_eq!(stage.len(), 64);
        assert!(!stage.is_empty());
        assert_eq!(stage.slice(0, 64), &[0u8; 64]);
        backing.read_slice_into(512, stage.slice_mut(0, 64)).expect("pinned read_slice_into");
        assert_eq!(stage.slice(0, 64), &data[512..576]);

        assert!(backing.read_slice(1000, 25).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn host_backing_nvme_aligned_plane_file_roundtrip() {
        let n_experts = 4;
        let b0 = 300;
        let b1 = NVME_DIRECT_ALIGN + 123;
        let b2 = 57;
        let p0: Vec<u8> = (0..n_experts * b0).map(|i| ((i * 13 + 3) & 0xff) as u8).collect();
        let p1: Vec<u8> = (0..n_experts * b1).map(|i| ((i * 29 + 11) & 0xff) as u8).collect();
        let p2: Vec<u8> = (0..n_experts * b2).map(|i| ((i * 41 + 5) & 0xff) as u8).collect();

        let path = temp_test_path("aligned_planes");
        let layout =
            write_aligned_plane_file(&path, &p0, &p1, Some(&p2), NVME_DIRECT_ALIGN).expect("write aligned plane file");
        assert_eq!(layout.p0_off, 0);
        assert_eq!(layout.p0_len, p0.len());
        assert_eq!(layout.p1_off % NVME_DIRECT_ALIGN as u64, 0);
        assert_eq!(layout.p1_len, p1.len());
        assert_eq!(layout.p2_off % NVME_DIRECT_ALIGN as u64, 0);
        assert_eq!(layout.p2_len, p2.len());
        assert_eq!(layout.align, NVME_DIRECT_ALIGN);

        for use_direct in [false, true] {
            let (np0, np1, np2) = open_aligned_plane_file(&path, &layout, use_direct).expect("open aligned plane file");
            let hb0 = HostBacking::Nvme(np0);
            let hb1 = HostBacking::Nvme(np1);
            let hb2 = HostBacking::Nvme(np2.expect("p2 present"));

            assert!(hb0.is_nvme());
            assert!(hb1.is_nvme());
            assert!(hb2.is_nvme());
            assert!(!hb0.is_pinned());
            assert_eq!(hb0.len(), p0.len());
            assert_eq!(hb1.len(), p1.len());
            assert_eq!(hb2.len(), p2.len());

            // Simulate staging each expert through a reusable single-expert PinnedPlane.
            let mut st0 = PinnedPlane::zeros(b0);
            let mut st1 = PinnedPlane::zeros(b1);
            let mut st2 = PinnedPlane::zeros(b2);
            for eid in 0..n_experts {
                hb0.read_slice_into(eid * b0, st0.slice_mut(0, b0)).expect("stage p0");
                hb1.read_slice_into(eid * b1, st1.slice_mut(0, b1)).expect("stage p1");
                hb2.read_slice_into(eid * b2, st2.slice_mut(0, b2)).expect("stage p2");
                assert_eq!(st0.slice(0, b0), &p0[eid * b0..(eid + 1) * b0]);
                assert_eq!(st1.slice(0, b1), &p1[eid * b1..(eid + 1) * b1]);
                assert_eq!(st2.slice(0, b2), &p2[eid * b2..(eid + 1) * b2]);
            }
            assert!(hb0.read_slice(p0.len() - 4, 5).is_err());
        }

        // Also verify optional p2 == None.
        let path_no_p2 = temp_test_path("aligned_planes_no_p2");
        let layout_no_p2 =
            write_aligned_plane_file(&path_no_p2, &p0, &p1, None, NVME_DIRECT_ALIGN).expect("write without p2");
        assert_eq!(layout_no_p2.p2_len, 0);
        let (_, _, np2_none) = open_aligned_plane_file(&path_no_p2, &layout_no_p2, false).expect("open without p2");
        assert!(np2_none.is_none());

        assert!(write_aligned_plane_file(&path_no_p2, &p0, &p1, None, 3000).is_err());

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&path_no_p2);
    }

    #[test]
    fn sharded_tiered_indexing_and_bounds_checks() {
        let (n_experts, e_lo, e_hi) = (16, 4, 8);
        let (b0, b1, b2) = (64, 16, 8);
        let n_local = e_hi - e_lo;

        // Exact shard plane sizing accepted; bad ranges and mismatched lengths rejected.
        assert!(UnifiedI8Matrix::validate_sharded_range_and_lens(
            n_experts,
            e_lo,
            e_hi,
            b0,
            b1,
            b2,
            n_local * b0,
            n_local * b1,
            Some(n_local * b2),
        )
        .is_ok());
        assert!(UnifiedI8Matrix::validate_sharded_range_and_lens(
            n_experts,
            e_lo,
            e_hi,
            b0,
            b1,
            0,
            n_local * b0,
            n_local * b1,
            None,
        )
        .is_ok());
        assert!(UnifiedI8Matrix::validate_sharded_range_and_lens(
            n_experts,
            e_lo,
            e_hi,
            b0,
            b1,
            0,
            n_local * b0,
            n_local * b1,
            Some(0),
        )
        .is_ok());
        // Empty or out-of-range shard intervals.
        assert!(
            UnifiedI8Matrix::validate_sharded_range_and_lens(n_experts, e_lo, e_lo, b0, b1, 0, 0, 0, None,).is_err()
        );
        assert!(UnifiedI8Matrix::validate_sharded_range_and_lens(n_experts, 12, 17, b0, b1, 0, 5 * b0, 5 * b1, None,)
            .is_err());
        // Full-`n_experts` plane length rejected for a shard (prevents silent over-allocation).
        assert!(UnifiedI8Matrix::validate_sharded_range_and_lens(
            n_experts,
            e_lo,
            e_hi,
            b0,
            b1,
            0,
            n_experts * b0,
            n_local * b1,
            None,
        )
        .is_err());
        assert!(UnifiedI8Matrix::validate_sharded_range_and_lens(
            n_experts,
            e_lo,
            e_hi,
            b0,
            b1,
            0,
            n_local * b0,
            n_local * b1 + 1,
            None,
        )
        .is_err());
        // Missing/mismatched/unexpected p2.
        assert!(UnifiedI8Matrix::validate_sharded_range_and_lens(
            n_experts,
            e_lo,
            e_hi,
            b0,
            b1,
            b2,
            n_local * b0,
            n_local * b1,
            None,
        )
        .is_err());
        assert!(UnifiedI8Matrix::validate_sharded_range_and_lens(
            n_experts,
            e_lo,
            e_hi,
            b0,
            b1,
            b2,
            n_local * b0,
            n_local * b1,
            Some((n_local - 1) * b2),
        )
        .is_err());
        assert!(UnifiedI8Matrix::validate_sharded_range_and_lens(
            n_experts,
            e_lo,
            e_hi,
            b0,
            b1,
            0,
            n_local * b0,
            n_local * b1,
            Some(b2),
        )
        .is_err());

        // Global eid -> local shard offset mapping & bounds enforcement.
        assert_eq!(TieredI8Matrix::shard_plane_offset(e_lo, e_hi, 4, b0).unwrap(), 0);
        assert_eq!(TieredI8Matrix::shard_plane_offset(e_lo, e_hi, 5, b0).unwrap(), b0);
        assert_eq!(TieredI8Matrix::shard_plane_offset(e_lo, e_hi, 7, b0).unwrap(), 3 * b0);
        assert!(TieredI8Matrix::shard_plane_offset(e_lo, e_hi, 3, b0).is_err());
        assert!(TieredI8Matrix::shard_plane_offset(e_lo, e_hi, 8, b0).is_err());
        assert!(TieredI8Matrix::shard_plane_offset(e_lo, e_hi, 15, b0).is_err());
        assert!(TieredI8Matrix::shard_plane_offset(0, n_experts, usize::MAX, b0).is_err());
        assert!(TieredI8Matrix::shard_plane_offset(0, 4, 3, usize::MAX).is_err());

        // Zero-copy fill directly into a sharded `PinnedPlane` and verify readback by global eid.
        let mut p0 = PinnedPlane::zeros(n_local * b0);
        for eid in e_lo..e_hi {
            let off = TieredI8Matrix::shard_plane_offset(e_lo, e_hi, eid, b0).unwrap();
            let dst = p0.slice_mut(off, b0);
            dst.fill(eid as u8);
        }
        let hb = HostBacking::Pinned(p0);
        for eid in e_lo..e_hi {
            let off = TieredI8Matrix::shard_plane_offset(e_lo, e_hi, eid, b0).unwrap();
            assert_eq!(hb.read_slice(off, b0).unwrap(), vec![eid as u8; b0]);
        }
    }
}
