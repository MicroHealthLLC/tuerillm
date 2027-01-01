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

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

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
/// Threshold above which Linux pinned host buffers use 2 MiB-aligned `mmap` + `cuMemHostRegister_v2`
/// to avoid `kcompactd` page-compaction freezes (MIT-attributed: `tandem.cpp`
/// `ggml/src/ggml-cuda/ggml-cuda.cu:2203-2258`).
pub const MMAP_PIN_THRESHOLD_BYTES: usize = 256 * 1024 * 1024;
/// Default deterministic seed for `xorshift64` stochastic admission rounding
/// (MIT-attributed: `tandem.cpp` `src/llama-moe-cache.cpp:842-849`).
pub const DEFAULT_ADMISSION_RNG_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
/// Fixed step size (`5%`) used by [`HybridShareController`] when adjusting VRAM admission share.
pub const HYBRID_SHARE_STEP: f64 = 0.05;
/// Minimum non-zero VRAM miss-admission share in [`HybridShareController`].
pub const HYBRID_SHARE_MIN: f64 = 0.10;
/// Size of the pinned-to-device DMA transfer used by [`probe_link`] (16 MiB).
const LINK_PROBE_BYTES: usize = 16 * 1024 * 1024;
#[cfg(target_os = "linux")]
const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;
#[cfg(target_os = "linux")]
const PAGE_SIZE_BYTES: usize = 4096;
/// Minimum host `MemAvailable` headroom above buffer size before issuing `madvise(MADV_HUGEPAGE)`.
#[cfg(target_os = "linux")]
const THP_HEADROOM_BYTES: usize = 8 * 1024 * 1024 * 1024;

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
    /// Deterministic `xorshift64` state for stochastic admission rounding.
    admission_rng: u64,
    pub policy: TieredSlotPolicy,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub prefetches: u64,
}

/// Advance a `xorshift64` PRNG state and return a uniform sample in `[0, 1)`.
/// MIT-attributed: `tandem.cpp` `src/llama-moe-cache.cpp:842-849`.
#[inline]
pub fn xorshift64_next_f64(state: &mut u64) -> f64 {
    let mut x = if *state == 0 { DEFAULT_ADMISSION_RNG_SEED } else { *state };
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Stochastically round an expected admission count: `floor(x) + (u < frac(x))`.
/// Prevents small `share * misses < 1` budgets (e.g. DeepSeek-V4.1: 6 experts/tok, `share = 0.15`)
/// from deterministically truncating to 0 copies and starving the VRAM cache.
/// MIT-attributed: `tandem.cpp` `src/llama-moe-cache.cpp:842-849`.
#[inline]
pub fn stochastic_round_admissions(x: f64, rng_state: &mut u64) -> usize {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    let base = x.floor();
    let frac = x - base;
    let extra = if frac > 0.0 && xorshift64_next_f64(rng_state) < frac { 1.0 } else { 0.0 };
    let total = base + extra;
    if total >= usize::MAX as f64 {
        usize::MAX
    } else {
        total as usize
    }
}

/// Compute a stochastically rounded VRAM admission budget for `misses` at admission fraction `share`.
/// MIT-attributed: `tandem.cpp` `src/llama-moe-cache.cpp:842-849`.
#[inline]
pub fn admission_count(share: f64, misses: usize, rng_state: &mut u64) -> usize {
    stochastic_round_admissions(share.clamp(0.0, 1.0) * misses as f64, rng_state).min(misses)
}

/// Dynamic eviction margin (`fr_mg`) and decay factor from measured CPU-vs-PCIe bandwidth ratio.
/// When `cpu_bw_ema / link_gbs >= 1.6`, returns `(max(2.0, round(1.2 * ratio)), 0.85)`;
/// otherwise returns `(0.0, 0.70)`.
/// MIT-attributed: `tandem.cpp` `src/llama-moe-cache.cpp:6321-6351`.
#[inline]
pub fn dynamic_eviction_params(cpu_bw_ema: f64, link_gbs: f64) -> (f32, f32) {
    if link_gbs.is_finite() && link_gbs > 0.0 && cpu_bw_ema.is_finite() && cpu_bw_ema > 0.0 {
        let ratio = cpu_bw_ema / link_gbs;
        if ratio >= 1.6 {
            let fr_mg = (1.2 * ratio).round().max(2.0) as f32;
            return (fr_mg, 0.85);
        }
    }
    (0.0, 0.70)
}

/// Measure effective pinned-host -> GPU H2D link bandwidth (GB/s) using 4 reps of an async copy
/// and taking the best of reps `1..=3` (rep `0` is warmup). Returns `0.0` if CUDA is unavailable.
/// MIT-attributed: `tandem.cpp` `src/llama-moe-cache.cpp:6321-6351`.
pub fn probe_link(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>) -> f64 {
    if !crate::driver_present() || ctx.bind_to_thread().is_err() {
        return 0.0;
    }
    let src = PinnedPlane::zeros(LINK_PROBE_BYTES);
    if !src.is_pinned() {
        return 0.0;
    }
    let Ok(mut dst) = stream.alloc_zeros::<u8>(LINK_PROBE_BYTES) else {
        return 0.0;
    };
    let (dst_ptr, _guard) = dst.device_ptr_mut(stream);
    let mut best_secs = f64::INFINITY;
    for rep in 0..4 {
        let t0 = Instant::now();
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — bounded pinned->device DMA bandwidth probe
        let rc = unsafe {
            cu::cuMemcpyHtoDAsync_v2(dst_ptr, src.ptr as *const c_void, LINK_PROBE_BYTES, stream.cu_stream())
        };
        if rc != cu::CUresult::CUDA_SUCCESS || stream.synchronize().is_err() {
            return 0.0;
        }
        if rep >= 1 {
            let secs = t0.elapsed().as_secs_f64();
            if secs > 0.0 && secs < best_secs {
                best_secs = secs;
            }
        }
    }
    drop(_guard);
    if best_secs.is_finite() && best_secs > 0.0 {
        (LINK_PROBE_BYTES as f64) / best_secs / 1e9
    } else {
        0.0
    }
}

/// Process-wide lazily cached PCIe H2D link bandwidth probe (GB/s), measured once on first call.
/// MIT-attributed: `tandem.cpp` `src/llama-moe-cache.cpp:6321-6351`.
pub fn probe_link_once(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>) -> f64 {
    static LINK_GBS: OnceLock<f64> = OnceLock::new();
    *LINK_GBS.get_or_init(|| probe_link(ctx, stream))
}

/// Metadata for ordering cache-miss experts between PCIe fetch and CPU execution.
/// MIT-attributed: `basalt` `src/core/expert_tier_fetch.cpp:415-439`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissFetchCandidate {
    pub eid: usize,
    /// Number of tokens sharing this expert in the current step (descending priority).
    pub token_count: usize,
    /// Whether this expert has earned promotion into a permanent/hot VRAM slot.
    pub promotes_permanent: bool,
    /// Serialized expert blob size in bytes (ascending priority: PCIe scales linearly with bytes,
    /// whereas CPU compute latency is nearly bitrate-independent).
    pub blob_bytes: usize,
}

/// Order cache misses for fetch:
/// 1. Most tokens sharing the expert descending (`token_count`),
/// 2. Permanent-slot promotion earners first (`promotes_permanent`),
/// 3. Smallest blob bytes ascending (`blob_bytes`),
/// 4. Expert id ascending as deterministic tie-breaker.
///
/// MIT-attributed: `basalt` `src/core/expert_tier_fetch.cpp:415-439`.
pub fn order_misses_for_fetch(misses: &mut [MissFetchCandidate]) {
    misses.sort_by(|a, b| {
        b.token_count
            .cmp(&a.token_count)
            .then_with(|| b.promotes_permanent.cmp(&a.promotes_permanent))
            .then_with(|| a.blob_bytes.cmp(&b.blob_bytes))
            .then_with(|| a.eid.cmp(&b.eid))
    });
}

/// Hybrid CPU/GPU miss-admission share and dynamic eviction controller.
///
/// Computes `target = clamp(round(link_gbs / (link_gbs + 2.25 * R) * 20.0) / 20.0, 0.10, share_max)`
/// where `R` is the slow EMA of CPU execution bandwidth (`cpu_bw_ema`), stepping `share` by `±0.05`
/// toward `target`. Keeps `gpu_only: true` by default so callers that have not wired concurrent
/// CPU expert execution remain completely safe.
///
/// MIT-attributed: `tandem.cpp` `src/llama-moe-cache.cpp:2286-2297, 6298-6317, 6321-6351`.
#[derive(Debug, Clone)]
pub struct HybridShareController {
    /// Measured PCIe H2D link bandwidth in GB/s.
    pub link_gbs: f64,
    /// Slow EMA of effective CPU expert bandwidth in GB/s (`R`).
    pub cpu_bw_ema: f64,
    /// EMA smoothing factor applied to new CPU bandwidth samples.
    pub ema_alpha: f64,
    /// Current miss-admission share sent to VRAM slots (in `[0.10, share_max]`).
    pub share: f64,
    /// Maximum allowed miss-admission share (clamped to `[0.10, 1.0]`).
    pub share_max: f64,
    /// Dynamic additive eviction margin (`fr_mg`).
    pub fr_mg: f32,
    /// Dynamic frequency decay (`0.85` when CPU-fast, `0.70` otherwise).
    pub decay: f32,
    /// Safe opt-in guard: when `true`, all misses stay on GPU (`admissions_for_misses == misses`).
    pub gpu_only: bool,
    /// Deterministic `xorshift64` state for stochastic admission rounding.
    pub rng_state: u64,
}

impl Default for HybridShareController {
    fn default() -> Self {
        Self::new(0.0, 1.0, true)
    }
}

impl HybridShareController {
    pub fn new(link_gbs: f64, share_max: f64, gpu_only: bool) -> Self {
        let clamped_max = share_max.clamp(HYBRID_SHARE_MIN, 1.0);
        let safe_link = if link_gbs.is_finite() && link_gbs > 0.0 { link_gbs } else { 0.0 };
        let (fr_mg, decay) = dynamic_eviction_params(0.0, safe_link);
        Self {
            link_gbs: safe_link,
            cpu_bw_ema: 0.0,
            ema_alpha: 0.15,
            share: clamped_max,
            share_max: clamped_max,
            fr_mg,
            decay,
            gpu_only,
            rng_state: DEFAULT_ADMISSION_RNG_SEED,
        }
    }

    /// Compute the quantized target VRAM share for `(link_gbs, cpu_bw_gbs, share_max)`.
    #[inline]
    pub fn target_share(link_gbs: f64, cpu_bw_gbs: f64, share_max: f64) -> f64 {
        let max_s = share_max.clamp(HYBRID_SHARE_MIN, 1.0);
        if !link_gbs.is_finite() || link_gbs <= 0.0 {
            return max_s;
        }
        let r = if cpu_bw_gbs.is_finite() && cpu_bw_gbs > 0.0 { cpu_bw_gbs } else { 0.0 };
        let raw = link_gbs / (link_gbs + 2.25 * r);
        let quantized = (raw * 20.0).round() / 20.0;
        quantized.clamp(HYBRID_SHARE_MIN, max_s)
    }

    /// Update the measured PCIe link bandwidth (GB/s) and refresh dynamic `(fr_mg, decay)`.
    pub fn observe_link_gbs(&mut self, link_gbs: f64) {
        if link_gbs.is_finite() && link_gbs > 0.0 {
            self.link_gbs = link_gbs;
            let (fr_mg, decay) = dynamic_eviction_params(self.cpu_bw_ema, self.link_gbs);
            self.fr_mg = fr_mg;
            self.decay = decay;
        }
    }

    /// Record a CPU expert execution bandwidth sample (GB/s), update `cpu_bw_ema`, refresh
    /// `(fr_mg, decay)`, and step `share` by `±0.05` toward [`Self::target_share`].
    pub fn observe_cpu_bw(&mut self, sample_gbs: f64) {
        if !sample_gbs.is_finite() || sample_gbs <= 0.0 {
            return;
        }
        if self.cpu_bw_ema <= 0.0 {
            self.cpu_bw_ema = sample_gbs;
        } else {
            let a = self.ema_alpha.clamp(0.0, 1.0);
            self.cpu_bw_ema = (1.0 - a) * self.cpu_bw_ema + a * sample_gbs;
        }
        let (fr_mg, decay) = dynamic_eviction_params(self.cpu_bw_ema, self.link_gbs);
        self.fr_mg = fr_mg;
        self.decay = decay;

        let target = Self::target_share(self.link_gbs, self.cpu_bw_ema, self.share_max);
        let diff = target - self.share;
        let next = if diff > HYBRID_SHARE_STEP {
            self.share + HYBRID_SHARE_STEP
        } else if diff < -HYBRID_SHARE_STEP {
            self.share - HYBRID_SHARE_STEP
        } else {
            target
        };
        self.share = ((next * 20.0).round() / 20.0).clamp(HYBRID_SHARE_MIN, self.share_max);
    }

    /// Stochastically rounded number of cache misses to admit into VRAM for this step.
    /// When `gpu_only` is `true`, always returns `misses`.
    #[inline]
    pub fn admissions_for_misses(&mut self, misses: usize) -> usize {
        if self.gpu_only {
            misses
        } else {
            admission_count(self.share, misses, &mut self.rng_state)
        }
    }

    /// Apply current dynamic `(fr_mg, decay)` to a [`TieredSlotPolicy`] when hybrid mode is active.
    #[inline]
    pub fn apply_to_policy(&self, policy: &mut TieredSlotPolicy) {
        if !self.gpu_only {
            policy.decay = self.decay;
            policy.margin = self.fr_mg;
        }
    }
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
            admission_rng: DEFAULT_ADMISSION_RNG_SEED,
            policy,
            hits: 0,
            misses: 0,
            evictions: 0,
            prefetches: 0,
        }
    }

    /// Stochastically round `share * misses` using this tracker's deterministic `xorshift64` state.
    #[inline]
    pub fn stochastic_admission_budget(&mut self, share: f64, misses: usize) -> usize {
        admission_count(share, misses, &mut self.admission_rng)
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
        self.plan_step_inner(unique_eids, None)
    }

    /// Resolve a set of unique routed experts while capping VRAM miss admissions using
    /// stochastic rounding (`floor(share * misses) + Bernoulli(frac)`). When `policy.gpu_only`
    /// is `true`, `share` is ignored so callers without CPU execution remain safe.
    pub fn plan_step_with_share(&mut self, unique_eids: &[usize], share: f64) -> SlotPlan {
        self.plan_step_inner(unique_eids, Some(share))
    }

    fn plan_step_inner(&mut self, unique_eids: &[usize], admission_share: Option<f64>) -> SlotPlan {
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

        let mut admit_remaining = match admission_share {
            Some(share) if !self.policy.gpu_only => admission_count(share, missing.len(), &mut self.admission_rng),
            _ => missing.len(),
        };

        // Pass 2: assign slots for missing experts.
        for e in missing {
            if !self.policy.gpu_only && admit_remaining == 0 {
                plan.cpu_fallback.push(e);
                continue;
            }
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
            admit_remaining = admit_remaining.saturating_sub(1);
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

/// Allocation backing mode for pinned/fallback host expert slabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostAllocKind {
    Heap,
    CudaHostAlloc,
    MmapRegistered { mmap_base: *mut u8, mmap_len: usize },
}

/// Parse `MemAvailable` (in bytes) from Linux `/proc/meminfo` text.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn parse_mem_available_bytes(meminfo: &str) -> Option<usize> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// Return `true` when host RAM has at least `len + 8 GiB` available so advising `MADV_HUGEPAGE`
/// will not trigger aggressive `kcompactd` reclaim stalls.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn should_advise_hugepage(len: usize, mem_available: Option<usize>) -> bool {
    const HEADROOM: usize = 8 * 1024 * 1024 * 1024;
    mem_available.is_some_and(|avail| avail >= len.saturating_add(HEADROOM))
}

#[cfg(target_os = "linux")]
mod linux_mmap_pin {
    use super::*;
    use std::ffi::c_int;

    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_PRIVATE: c_int = 0x02;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "s390x"
    ))]
    const LINUX_MAP_ANONYMOUS: Option<c_int> = Some(0x20);
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "s390x"
    )))]
    const LINUX_MAP_ANONYMOUS: Option<c_int> = None;

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "s390x"
    ))]
    const LINUX_MADV_HUGEPAGE: Option<c_int> = Some(14);
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "s390x"
    )))]
    const LINUX_MADV_HUGEPAGE: Option<c_int> = None;

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }

    /// Allocate a 2 MiB-aligned anonymous Linux mapping for buffers `>= 256 MiB`, conditionally
    /// advise `MADV_HUGEPAGE` when `MemAvailable >= len + 8 GiB`, and register with CUDA via
    /// `cuMemHostRegister_v2(..., PORTABLE | DEVICEMAP)`.
    /// MIT-attributed: `tandem.cpp` `ggml/src/ggml-cuda/ggml-cuda.cu:2203-2258`.
    pub(crate) fn try_alloc(len: usize) -> Option<(*mut u8, HostAllocKind)> {
        if len < MMAP_PIN_THRESHOLD_BYTES {
            return None;
        }
        let map_anon = LINUX_MAP_ANONYMOUS?;
        let mmap_len = len.checked_add(HUGE_PAGE_BYTES)?;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Linux anonymous mmap to avoid kcompactd pinned-RAM stalls
        let base =
            unsafe { mmap(std::ptr::null_mut(), mmap_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | map_anon, -1, 0) };
        if base == MAP_FAILED || base.is_null() {
            return None;
        }
        let base_addr = base as usize;
        let aligned_addr = (base_addr + HUGE_PAGE_BYTES - 1) & !(HUGE_PAGE_BYTES - 1);
        let aligned_ptr = aligned_addr as *mut u8;
        let reg_len = (len + PAGE_SIZE_BYTES - 1) & !(PAGE_SIZE_BYTES - 1);
        debug_assert!(aligned_addr - base_addr + reg_len <= mmap_len);

        if let Some(madv_hp) = LINUX_MADV_HUGEPAGE {
            let mem_avail = std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| parse_mem_available_bytes(&s));
            if should_advise_hugepage(reg_len, mem_avail) {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — conditional MADV_HUGEPAGE on freshly mapped anon region
                let _ = unsafe { madvise(aligned_ptr as *mut c_void, reg_len, madv_hp) };
            }
        }

        let flags = cu::CU_MEMHOSTREGISTER_PORTABLE | cu::CU_MEMHOSTREGISTER_DEVICEMAP;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — register 2 MiB-aligned anon mmap with CUDA driver
        let rc = unsafe { cu::cuMemHostRegister_v2(aligned_ptr as *mut c_void, reg_len, flags) };
        if rc != cu::CUresult::CUDA_SUCCESS {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — release anon mmap after registration failure
            unsafe {
                let _ = munmap(base, mmap_len);
            }
            return None;
        }
        let _ = THP_HEADROOM_BYTES;
        Some((aligned_ptr, HostAllocKind::MmapRegistered { mmap_base: base as *mut u8, mmap_len }))
    }

    pub(crate) unsafe fn unmap(mmap_base: *mut u8, mmap_len: usize) {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — release registered anon mmap on Drop
        let _ = munmap(mmap_base as *mut c_void, mmap_len);
    }
}

/// Try the Linux 2 MiB-aligned `mmap` + `cuMemHostRegister_v2` fast path (`>= 256 MiB`).
/// Returns `None` on non-Linux, buffers below [`MMAP_PIN_THRESHOLD_BYTES`], or driver error.
pub(crate) fn try_alloc_mmap_pinned(len: usize) -> Option<(*mut u8, HostAllocKind)> {
    #[cfg(target_os = "linux")]
    {
        linux_mmap_pin::try_alloc(len)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = len;
        None
    }
}

/// Release a host slab allocated by [`try_alloc_mmap_pinned`] or `cuMemHostAlloc`.
///
/// # Safety
/// `ptr` and `kind` must come from a live allocation owned exclusively by the caller, and no
/// in-flight GPU DMA may reference `[ptr, ptr + len)`.
pub(crate) unsafe fn free_host_alloc(ptr: *mut u8, kind: HostAllocKind) {
    if ptr.is_null() {
        return;
    }
    match kind {
        HostAllocKind::Heap => {}
        HostAllocKind::CudaHostAlloc => {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host free
            let _ = cu::cuMemFreeHost(ptr as *mut c_void);
        }
        HostAllocKind::MmapRegistered { mmap_base, mmap_len } => {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA unregister mmap pinned host buffer
            let _ = cu::cuMemHostUnregister(ptr as *mut c_void);
            #[cfg(target_os = "linux")]
            linux_mmap_pin::unmap(mmap_base, mmap_len);
            #[cfg(not(target_os = "linux"))]
            let _ = (mmap_base, mmap_len);
        }
    }
}

/// Page-locked host buffer holding canonical `(p0, p1, p2)` bytes for zero-repack PCIe DMA.
pub struct PinnedPlane {
    ptr: *mut u8,
    len: usize,
    alloc_kind: HostAllocKind,
    fallback: Vec<u8>,
}

// SAFETY: Read-only after initialization until `Drop`.
unsafe impl Send for PinnedPlane {}
unsafe impl Sync for PinnedPlane {}

impl PinnedPlane {
    pub fn from_bytes(src: &[u8]) -> Self {
        let len = src.len();
        if len == 0 {
            return Self { ptr: std::ptr::null_mut(), len: 0, alloc_kind: HostAllocKind::Heap, fallback: Vec::new() };
        }
        if crate::driver_present() {
            if let Some((ptr, alloc_kind)) = try_alloc_mmap_pinned(len) {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — copy into registered mmap pinned buffer
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, len) };
                return Self { ptr, len, alloc_kind, fallback: Vec::new() };
            }
            let mut raw: *mut c_void = std::ptr::null_mut();
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host alloc/free
            let rc = unsafe { cu::cuMemHostAlloc(&mut raw, len, cu::CU_MEMHOSTALLOC_PORTABLE) };
            if rc == cu::CUresult::CUDA_SUCCESS && !raw.is_null() {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host copy
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), raw as *mut u8, len) };
                return Self {
                    ptr: raw as *mut u8,
                    len,
                    alloc_kind: HostAllocKind::CudaHostAlloc,
                    fallback: Vec::new(),
                };
            }
        }
        let mut fallback = src.to_vec();
        let ptr = fallback.as_mut_ptr();
        Self { ptr, len, alloc_kind: HostAllocKind::Heap, fallback }
    }

    /// Allocate a zero-initialized page-locked host buffer (falls back to `Vec<u8>` without CUDA).
    pub fn zeros(len: usize) -> Self {
        if len == 0 {
            return Self { ptr: std::ptr::null_mut(), len: 0, alloc_kind: HostAllocKind::Heap, fallback: Vec::new() };
        }
        if crate::driver_present() {
            // Anonymous Linux mmap pages are already zero-filled by the kernel.
            if let Some((ptr, alloc_kind)) = try_alloc_mmap_pinned(len) {
                return Self { ptr, len, alloc_kind, fallback: Vec::new() };
            }
            let mut raw: *mut c_void = std::ptr::null_mut();
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host alloc/free
            let rc = unsafe { cu::cuMemHostAlloc(&mut raw, len, cu::CU_MEMHOSTALLOC_PORTABLE) };
            if rc == cu::CUresult::CUDA_SUCCESS && !raw.is_null() {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — zero-initialize CUDA pinned host buffer
                unsafe { std::ptr::write_bytes(raw as *mut u8, 0, len) };
                return Self {
                    ptr: raw as *mut u8,
                    len,
                    alloc_kind: HostAllocKind::CudaHostAlloc,
                    fallback: Vec::new(),
                };
            }
        }
        let mut fallback = vec![0u8; len];
        let ptr = fallback.as_mut_ptr();
        Self { ptr, len, alloc_kind: HostAllocKind::Heap, fallback }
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
        if self.is_pinned() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — bounds-checked pinned host view
            unsafe { std::slice::from_raw_parts(self.ptr.add(off), size) }
        } else {
            &self.fallback[off..off + size]
        }
    }

    #[inline]
    pub fn slice_mut(&mut self, off: usize, size: usize) -> &mut [u8] {
        assert!(off + size <= self.len);
        if self.is_pinned() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — bounds-checked mutable pinned host view
            unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off), size) }
        } else {
            &mut self.fallback[off..off + size]
        }
    }

    #[inline]
    pub fn is_pinned(&self) -> bool {
        !matches!(self.alloc_kind, HostAllocKind::Heap)
    }
}

impl Drop for PinnedPlane {
    fn drop(&mut self) {
        if self.is_pinned() && !self.ptr.is_null() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host free / unregister + munmap
            unsafe { free_host_alloc(self.ptr, self.alloc_kind) };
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

    /// Serialized `(p0 + p1 + p2)` size in bytes for a single expert.
    #[inline]
    pub fn expert_bytes(&self) -> usize {
        self.b0 + self.b1 + self.b2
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

    /// Read-only view of one expert's canonical `(p0, p1, p2)` bytes in pinned host RAM.
    ///
    /// Returns `None` when any plane is NVMe-backed (`HostBacking::Nvme`) or when `eid` lies
    /// outside this matrix's local shard range `[e_lo, e_hi)`, so callers cleanly route those
    /// experts over GPU / `io_uring`.
    #[inline]
    #[allow(clippy::type_complexity)]
    pub fn host_expert_planes(&self, eid: usize) -> Option<(&[u8], &[u8], Option<&[u8]>)> {
        if eid < self.e_lo || eid >= self.e_hi {
            return None;
        }
        let local = eid - self.e_lo;
        let p0 = match &self.host_p0 {
            HostBacking::Pinned(p) => p.slice(local.checked_mul(self.b0)?, self.b0),
            HostBacking::Nvme(_) => return None,
        };
        let p1 = match &self.host_p1 {
            HostBacking::Pinned(p) => p.slice(local.checked_mul(self.b1)?, self.b1),
            HostBacking::Nvme(_) => return None,
        };
        let p2 = match (&self.host_p2, self.b2) {
            (Some(HostBacking::Pinned(p)), b2) if b2 > 0 => Some(p.slice(local.checked_mul(b2)?, b2)),
            (Some(HostBacking::Nvme(_)), b2) if b2 > 0 => return None,
            _ => None,
        };
        Some((p0, p1, p2))
    }

    /// Compute `y[0..n_out] = W_eid * x[0..n_in]` directly over this matrix's pinned `(p0, p1, p2)`
    /// host planes using parallel AVX2/FMA (with scalar fallback).
    pub fn cpu_matvec_expert(&self, eid: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        let (p0, p1, p2) = self
            .host_expert_planes(eid)
            .ok_or_else(|| anyhow::anyhow!("TieredI8Matrix::cpu_matvec_expert: expert {eid} not pinned on host"))?;
        cpu_matvec_planes(self.kind, self.n_in, self.n_out, p0, p1, p2, x, y)
    }

    /// Compute `ys[r][0..n_out] = W_eid * xs[r][0..n_in]` for multiple rows sharing `eid`,
    /// reading `W_eid`'s `(p0, p1, p2)` host planes from DDR4 only once.
    pub fn cpu_matvec_expert_batch(&self, eid: usize, xs: &[&[f32]], ys: &mut [&mut [f32]]) -> Result<()> {
        let (p0, p1, p2) = self.host_expert_planes(eid).ok_or_else(|| {
            anyhow::anyhow!("TieredI8Matrix::cpu_matvec_expert_batch: expert {eid} not pinned on host")
        })?;
        cpu_matvec_planes_batch(self.kind, self.n_in, self.n_out, p0, p1, p2, xs, ys)
    }
}

// ============================================================================================
// Wave 6E: Parallel AVX2/FMA CPU cold-expert matvec over canonical (p0, p1, p2) host planes
// ============================================================================================

/// True unless `TLLM_MOE_NO_CPU_FALLBACK` is set to a non-empty value other than `"0"`.
/// Opt-in CPU cold-expert fallback for `UnifiedMoeLayer::Tiered` (`TLLM_MOE_CPU_FALLBACK=1`).
/// Defaults to `false` (GPU-only) because live head-to-head A/B testing on `dsc-llmnode3`
/// (`GLM-5.3-Flash`, 4× RTX A5000 + 2× Xeon E5-2697A v4) measured GPU-only faster at every batch
/// (`B=1: 7.5 vs 5.5`, `B=5: 20.7 vs 13.2`, `B=32: 32.9 vs 16.6 tok/s`).
pub fn cpu_fallback_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("TLLM_MOE_NO_CPU_FALLBACK").is_ok_and(|v| v == "0")
            || std::env::var("TLLM_MOE_CPU_FALLBACK").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// Detect physical CPU core count on Linux via `/sys/devices/system/cpu/cpu*/topology`,
/// falling back to `available_parallelism() / 2` (minimum `1`).
pub fn detect_physical_cores() -> usize {
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
            let mut seen: Vec<(u32, u32)> = Vec::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(s) = name.to_str() else { continue };
                let Some(rest) = s.strip_prefix("cpu") else { continue };
                if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                    continue;
                }
                let topo = entry.path().join("topology");
                let pkg = std::fs::read_to_string(topo.join("physical_package_id"))
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok());
                let core =
                    std::fs::read_to_string(topo.join("core_id")).ok().and_then(|v| v.trim().parse::<u32>().ok());
                if let (Some(p), Some(c)) = (pkg, core) {
                    if !seen.contains(&(p, c)) {
                        seen.push((p, c));
                    }
                }
            }
            if !seen.is_empty() {
                return seen.len();
            }
        }
    }
    std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1))
}

/// Thread count for CPU cold-expert matvec (`TLLM_MOE_CPU_THREADS` override, else physical cores).
pub fn moe_cpu_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("TLLM_MOE_CPU_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(detect_physical_cores)
            .max(1)
    })
}

/// Number of `spin_loop()` iterations before a worker parks on its `Condvar` when idle
/// (~50-150 us on x86_64, matching `llama.cpp`'s `ggml_threadpool` / `tandem.cpp`).
const CPU_MOE_SPIN_ITERS: usize = 5000;

#[derive(Clone, Copy)]
struct CpuMoeJob {
    data: *const c_void,
    func: fn(*const c_void, usize, usize),
    n_items: usize,
    n_threads: usize,
}

// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — immutable job descriptor shared strictly within one `job_gen` while caller blocks until `pending == 0`
unsafe impl Send for CpuMoeJob {}
// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — immutable job descriptor shared strictly within one `job_gen` while caller blocks until `pending == 0`
unsafe impl Sync for CpuMoeJob {}

struct CpuMoePoolInner {
    job_gen: AtomicU64,
    job: UnsafeCell<CpuMoeJob>,
    pending: AtomicUsize,
    shutdown: AtomicBool,
    park_mu: Mutex<u64>,
    park_cv: Condvar,
    parked: AtomicUsize,
}

// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — `job` is written exclusively under `call_lock` before `job_gen` SeqCst store and read only after `job_gen` Acquire/SeqCst load before `pending` hits 0
unsafe impl Send for CpuMoePoolInner {}
// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — `job` is written exclusively under `call_lock` before `job_gen` SeqCst store and read only after `job_gen` Acquire/SeqCst load before `pending` hits 0
unsafe impl Sync for CpuMoePoolInner {}

struct PendingGuard<'a>(&'a AtomicUsize);

impl Drop for PendingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct WaitPending<'a>(&'a AtomicUsize);

impl Drop for WaitPending<'_> {
    fn drop(&mut self) {
        let mut spins = 0usize;
        while self.0.load(Ordering::Acquire) != 0 {
            if spins < CPU_MOE_SPIN_ITERS {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }
}

fn cpu_moe_trampoline<F: Fn(usize, usize) + Sync>(data: *const c_void, start: usize, end: usize) {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — `data` borrows the caller's live stack closure until `WaitPending` observes `pending == 0`
    let f = unsafe { &*(data as *const F) };
    f(start, end);
}

fn cpu_moe_noop(_data: *const c_void, _start: usize, _end: usize) {}

/// Zero-allocation persistent spinning thread pool for CPU cold-expert matvec,
/// modeled on `llama.cpp`'s `ggml_threadpool` / `tandem.cpp`.
///
/// Spawns `n_threads - 1` persistent workers once (`tllm-moe-cpu-{i}`); the calling thread
/// executes chunk `0` itself. Concurrent callers (e.g. multiple EP ranks) serialize via
/// `call_lock` so all cores cooperatively execute each expert matrix without oversubscription.
pub struct CpuMoePool {
    n_threads: usize,
    n_workers: usize,
    call_lock: Mutex<()>,
    inner: Arc<CpuMoePoolInner>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl CpuMoePool {
    /// Create a new pool with up to `n_threads` total participating threads (caller + workers).
    pub fn new(n_threads: usize) -> Self {
        let target = n_threads.max(1);
        let inner = Arc::new(CpuMoePoolInner {
            job_gen: AtomicU64::new(0),
            job: UnsafeCell::new(CpuMoeJob { data: std::ptr::null(), func: cpu_moe_noop, n_items: 0, n_threads: 1 }),
            pending: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            park_mu: Mutex::new(0),
            park_cv: Condvar::new(),
            parked: AtomicUsize::new(0),
        });
        let mut workers = Vec::with_capacity(target.saturating_sub(1));
        for _ in 1..target {
            let tid = workers.len() + 1;
            let worker_inner = Arc::clone(&inner);
            let handle = std::thread::Builder::new().name(format!("tllm-moe-cpu-{tid}")).spawn(move || {
                cpu_moe_worker_loop(tid, worker_inner);
            });
            if let Ok(h) = handle {
                workers.push(h);
            }
        }
        let n_workers = workers.len();
        Self { n_threads: n_workers + 1, n_workers, call_lock: Mutex::new(()), inner, workers }
    }

    /// Process-wide lazily initialized pool sized to [`moe_cpu_threads`].
    pub fn global() -> &'static Self {
        static CPU_MOE_POOL: OnceLock<CpuMoePool> = OnceLock::new();
        CPU_MOE_POOL.get_or_init(|| Self::new(moe_cpu_threads()))
    }

    /// Execute `f(start, end)` over disjoint contiguous subranges partitioning `0..n_items`.
    pub fn parallel_for<F>(&self, n_items: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if n_items == 0 {
            return;
        }
        let active_threads = self.n_threads.min(n_items).max(1);
        if active_threads == 1 || self.n_workers == 0 {
            f(0, n_items);
            return;
        }

        let _call_guard = self.call_lock.lock().unwrap_or_else(|e| e.into_inner());
        let job = CpuMoeJob {
            data: (&f as *const F) as *const c_void,
            func: cpu_moe_trampoline::<F>,
            n_items,
            n_threads: active_threads,
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — exclusive writer under `call_lock`, published via `job_gen` SeqCst store below
        unsafe {
            *self.inner.job.get() = job;
        }
        self.inner.pending.store(self.n_workers, Ordering::Relaxed);
        let next_gen = self.inner.job_gen.load(Ordering::Relaxed).wrapping_add(1);
        self.inner.job_gen.store(next_gen, Ordering::SeqCst);
        if self.inner.parked.load(Ordering::SeqCst) > 0 {
            let mut pg = self.inner.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            *pg = next_gen;
            self.inner.park_cv.notify_all();
        }

        // Wait for all workers before returning (or unwinding) so `f` stays valid.
        let _wait_guard = WaitPending(&self.inner.pending);
        let chunk = n_items.div_ceil(active_threads);
        f(0, chunk.min(n_items));
    }
}

impl Drop for CpuMoePool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::SeqCst);
        {
            let _pg = self.inner.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.inner.park_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn cpu_moe_worker_loop(tid: usize, inner: Arc<CpuMoePoolInner>) {
    let mut seen_gen = 0u64;
    loop {
        let mut g = inner.job_gen.load(Ordering::Acquire);
        if g == seen_gen {
            for _ in 0..CPU_MOE_SPIN_ITERS {
                std::hint::spin_loop();
                g = inner.job_gen.load(Ordering::Acquire);
                if g != seen_gen || inner.shutdown.load(Ordering::Acquire) {
                    break;
                }
            }
        }
        if g == seen_gen {
            if inner.shutdown.load(Ordering::Acquire) {
                return;
            }
            let mut parked_gen = inner.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            inner.parked.fetch_add(1, Ordering::SeqCst);
            while {
                g = inner.job_gen.load(Ordering::SeqCst);
                g == seen_gen && !inner.shutdown.load(Ordering::SeqCst)
            } {
                parked_gen = inner.park_cv.wait(parked_gen).unwrap_or_else(|e| e.into_inner());
            }
            inner.parked.fetch_sub(1, Ordering::SeqCst);
            drop(parked_gen);
            if g == seen_gen && inner.shutdown.load(Ordering::SeqCst) {
                return;
            }
        }
        seen_gen = g;
        let _pending_guard = PendingGuard(&inner.pending);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — synchronized by `job_gen` Acquire/SeqCst load above; caller waits for `pending == 0` before overwriting
        let job = unsafe { *inner.job.get() };
        if tid < job.n_threads {
            let chunk = job.n_items.div_ceil(job.n_threads);
            let start = tid * chunk;
            if start < job.n_items {
                let end = (start + chunk).min(job.n_items);
                (job.func)(job.data, start, end);
            }
        }
    }
}

/// CPU SwiGLU matching `ling_swiglu_f32` clamping semantics exactly:
/// - `limit < -1e-6`: `g = g.min(-limit)`, `u = u.clamp(limit, -limit)`
/// - `limit >  1e-6`: `g = g.clamp(-limit, limit)`, `u = u.clamp(-limit, limit)`
/// - `gate[i] = silu(g) * u`
#[inline]
pub fn cpu_swiglu_inplace(gate: &mut [f32], up: &[f32], limit: f32) {
    debug_assert_eq!(gate.len(), up.len());
    if limit < -1e-6 {
        let lim = -limit;
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            let gv = (*g).min(lim);
            let uv = u.clamp(limit, lim);
            *g = (gv / (1.0 + (-gv).exp())) * uv;
        }
    } else if limit > 1e-6 {
        let lo = -limit;
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            let gv = (*g).clamp(lo, limit);
            let uv = u.clamp(lo, limit);
            *g = (gv / (1.0 + (-gv).exp())) * uv;
        }
    } else {
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            let gv = *g;
            *g = (gv / (1.0 + (-gv).exp())) * u;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
}

const IQ3XXS_LUT: [i8; 16] = [-62, -52, -44, -36, -28, -20, -12, -4, 4, 12, 20, 28, 36, 44, 52, 62];
const IQ4NL_LUT: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
const NVFP4_LUT: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
const IQ2_LUT: [i8; 8] = [-43, -25, -8, 8, 25, 43, 0, 0];
const IQ1_MAG_LUT: [i8; 4] = [1, 7, 9, 0];
const Q2_0_LUT: [i8; 4] = [-1, 0, 1, 2];

#[inline]
fn i8_ue4m3_half_cpu(x: u8) -> f32 {
    if x == 0x7F {
        return 0.0;
    }
    let u = ((x & 0x7F) as u32) << 20;
    let is_sub = (x & 0x78) == 0;
    let bias = if is_sub { 0x3C00_0000u32 } else { 0x3B80_0000u32 };
    let r = f32::from_bits(u.wrapping_add(bias));
    if is_sub {
        r - (1.0 / 128.0)
    } else {
        r
    }
}

#[inline]
fn i8_e8m0_half_cpu(e: u8) -> f32 {
    if e == 0 {
        0.5 * 5.877_472e-39
    } else {
        f32::from_bits(((e as u32) - 1) << 23)
    }
}

#[inline]
fn ld_f16(bytes: &[u8], off: usize) -> f32 {
    half::f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
}

#[inline]
fn ld_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn ld_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn i8tc_kind_has_min(kind: I8tcKind) -> bool {
    matches!(kind, I8tcKind::Q4K | I8tcKind::Q5K | I8tcKind::Q2K | I8tcKind::Q5_1)
}

#[inline]
fn i8tc_plane_min_bytes(kind: I8tcKind, n_in: usize, n_pad: usize) -> (usize, usize, usize) {
    let kg = n_in / 32;
    let sb = n_in / 256;
    let nb = n_pad / 64;
    match kind {
        I8tcKind::Q8_0 => (kg * nb * 128 * 16, kg * nb * 8 * 16, 0),
        I8tcKind::Q4K => (kg * nb * 64 * 16, kg * nb * 8 * 16, sb * nb * 16 * 16),
        I8tcKind::Q5K => (kg * nb * (64 * 16 + 32 * 8), kg * nb * 8 * 16, sb * nb * 16 * 16),
        I8tcKind::Q6K => (kg * nb * (64 * 16 + 32 * 16), kg * nb * 8 * 16, sb * nb * 8 * 16),
        I8tcKind::Q2K => (kg * nb * 32 * 16, kg * nb * 8 * 16, sb * nb * 16 * 16),
        I8tcKind::Q3K => (kg * nb * 32 * 16, kg * nb * 32 * 8, (kg + sb) * nb * 8 * 16),
        I8tcKind::Iq3S | I8tcKind::Iq3Xxs | I8tcKind::Iq4Xs => (kg * nb * 64 * 16, kg * nb * 8 * 8, sb * nb * 8 * 16),
        I8tcKind::Iq2XxsQ4 | I8tcKind::Iq2Q4 => (kg * nb * 64 * 16, kg * nb * 8 * 8, sb * nb * 8 * 16),
        I8tcKind::Iq1S | I8tcKind::Iq1M => (kg * nb * (32 * 16 + 32 * 8), kg * nb * 8 * 8, sb * nb * 8 * 16),
        I8tcKind::Q2_0 => (kg * nb * 32 * 16, (kg / 2) * nb * 8 * 16, 0),
        I8tcKind::Nvfp4 => (kg * nb * 64 * 16, kg * nb * 8 * 16, 0),
        I8tcKind::Q5_0 => (kg * nb * (64 * 16 + 32 * 8), kg * nb * 8 * 16, 0),
        I8tcKind::Q5_1 => (kg * nb * (64 * 16 + 32 * 8), kg * nb * 16 * 16, 0),
        I8tcKind::Q1_0 => (kg * nb * 32 * 8, (kg / 4) * nb * 8 * 16, 0),
        I8tcKind::Q4_0 | I8tcKind::Iq4Nl => (kg * nb * 64 * 16, kg * nb * 8 * 16, 0),
        I8tcKind::Mxfp4 => (kg * nb * 64 * 16, kg * nb * 8 * 8, 0),
    }
}

/// Decode one `(nb, grp, kg)` tile (8 rows `j=0..8` × 32 weights split into `q_lo[16]` / `q_hi[16]`)
/// directly from canonical `(p0, p1, p2)` bytes matching `tllm_int8_marlin.cu` bit-for-bit.
///
/// The effective contribution of row `j` for this K-group is:
/// `d_lo[j] * dot(x[0..16], q_lo[j]) + d_hi[j] * dot(x[16..32], q_hi[j])`
/// `+ m_lo[j] * sum(x[0..16]) + m_hi[j] * sum(x[16..32])`.
#[allow(clippy::too_many_arguments)]
fn decode_i8tc_tile_k32(
    kind: I8tcKind,
    p0: &[u8],
    p1: &[u8],
    p2: Option<&[u8]>,
    k_grps: usize,
    n_blks: usize,
    nb: usize,
    grp: usize,
    kg: usize,
    q_lo: &mut [[i8; 16]; 8],
    q_hi: &mut [[i8; 16]; 8],
    d_lo: &mut [f32; 8],
    d_hi: &mut [f32; 8],
    m_lo: &mut [f32; 8],
    m_hi: &mut [f32; 8],
) {
    let gid = kg * n_blks + nb;
    let sb = kg >> 3;
    let lane_base = grp * 4;
    let tot_g = k_grps * n_blks;

    match kind {
        I8tcKind::Q8_0 => {
            let q_base = gid * 2048;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                for half_j in 0..4 {
                    let off = q_base + (lane + half_j * 32) * 16;
                    let j0 = half_j * 2;
                    let j1 = j0 + 1;
                    for e in 0..4 {
                        q_lo[j0][k0 + e] = p0[off + e] as i8;
                        q_hi[j0][k0 + e] = p0[off + 4 + e] as i8;
                        q_lo[j1][k0 + e] = p0[off + 8 + e] as i8;
                        q_hi[j1][k0 + e] = p0[off + 12 + e] as i8;
                    }
                }
            }
            let s_off = (gid * 8 + grp) * 16;
            for j in 0..8 {
                let d = ld_f16(p1, s_off + j * 2);
                d_lo[j] = d;
                d_hi[j] = d;
                m_lo[j] = 0.0;
                m_hi[j] = 0.0;
            }
        }
        I8tcKind::Q4K => {
            let q_base = gid * 1024;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let lo_off = q_base + lane * 16;
                let hi_off = q_base + (lane + 32) * 16;
                for j in 0..8 {
                    let w = if j < 4 { ld_u32(p0, lo_off + j * 4) } else { ld_u32(p0, hi_off + (j - 4) * 4) };
                    for e in 0..4 {
                        let b = (w >> (e * 8)) & 0xFF;
                        q_lo[j][k0 + e] = (b & 0xF) as i8;
                        q_hi[j][k0 + e] = (b >> 4) as i8;
                    }
                }
            }
            let sm_off = (gid * 8 + grp) * 16;
            let p2b = p2.expect("Q4K requires p2");
            let dd_off = ((sb * n_blks + nb) * 16 + grp * 2) * 16;
            for j in 0..8 {
                let d = ld_f16(p2b, dd_off + j * 2) * (p1[sm_off + j] as f32);
                let mn = -ld_f16(p2b, dd_off + 16 + j * 2) * (p1[sm_off + 8 + j] as f32);
                d_lo[j] = d;
                d_hi[j] = d;
                m_lo[j] = mn;
                m_hi[j] = mn;
            }
        }
        I8tcKind::Q5K => {
            let q_base = gid * 1024;
            let h_base = tot_g * 1024 + gid * 256;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let lo_off = q_base + lane * 16;
                let hi_off = q_base + (lane + 32) * 16;
                let h_off = h_base + lane * 8;
                for j in 0..8 {
                    let w = if j < 4 { ld_u32(p0, lo_off + j * 4) } else { ld_u32(p0, hi_off + (j - 4) * 4) };
                    let h8 = p0[h_off + j];
                    for e in 0..4 {
                        let b = (w >> (e * 8)) & 0xFF;
                        let hi_lo = ((h8 >> e) & 1) << 4;
                        let hi_hi = ((h8 >> (e + 4)) & 1) << 4;
                        q_lo[j][k0 + e] = ((b & 0xF) as u8 | hi_lo) as i8;
                        q_hi[j][k0 + e] = ((b >> 4) as u8 | hi_hi) as i8;
                    }
                }
            }
            let sm_off = (gid * 8 + grp) * 16;
            let p2b = p2.expect("Q5K requires p2");
            let dd_off = ((sb * n_blks + nb) * 16 + grp * 2) * 16;
            for j in 0..8 {
                let d = ld_f16(p2b, dd_off + j * 2) * (p1[sm_off + j] as f32);
                let mn = -ld_f16(p2b, dd_off + 16 + j * 2) * (p1[sm_off + 8 + j] as f32);
                d_lo[j] = d;
                d_hi[j] = d;
                m_lo[j] = mn;
                m_hi[j] = mn;
            }
        }
        I8tcKind::Q6K => {
            let q_base = gid * 1024;
            let h_base = tot_g * 1024 + gid * 512;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let lo_off = q_base + lane * 16;
                let hi_off = q_base + (lane + 32) * 16;
                let h_off = h_base + lane * 16;
                for j in 0..8 {
                    let w = if j < 4 { ld_u32(p0, lo_off + j * 4) } else { ld_u32(p0, hi_off + (j - 4) * 4) };
                    let h16 = ld_u16(p0, h_off + j * 2);
                    for e in 0..4 {
                        let b = (w >> (e * 8)) & 0xFF;
                        let ql = (b & 0xF) | ((((h16 >> (e * 2)) & 3) as u32) << 4);
                        let qh = (b >> 4) | ((((h16 >> (8 + e * 2)) & 3) as u32) << 4);
                        q_lo[j][k0 + e] = (ql as i32 - 32) as i8;
                        q_hi[j][k0 + e] = (qh as i32 - 32) as i8;
                    }
                }
            }
            let sc_off = (gid * 8 + grp) * 16;
            let p2b = p2.expect("Q6K requires p2");
            let d_off = ((sb * n_blks + nb) * 8 + grp) * 16;
            for j in 0..8 {
                let d = ld_f16(p2b, d_off + j * 2);
                d_lo[j] = d * (p1[sc_off + j * 2] as i8 as f32);
                d_hi[j] = d * (p1[sc_off + j * 2 + 1] as i8 as f32);
                m_lo[j] = 0.0;
                m_hi[j] = 0.0;
            }
        }
        I8tcKind::Q2K => {
            let q_base = gid * 512;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let off = q_base + lane * 16;
                for j in 0..8 {
                    let qw = ld_u16(p0, off + j * 2);
                    for e in 0..4 {
                        q_lo[j][k0 + e] = ((qw >> (e * 2)) & 3) as i8;
                        q_hi[j][k0 + e] = ((qw >> (8 + e * 2)) & 3) as i8;
                    }
                }
            }
            let sm_off = (gid * 8 + grp) * 16;
            let p2b = p2.expect("Q2K requires p2");
            let dd_off = ((sb * n_blks + nb) * 16 + grp * 2) * 16;
            for j in 0..8 {
                let dj = ld_f16(p2b, dd_off + j * 2);
                let mj = ld_f16(p2b, dd_off + 16 + j * 2);
                let sm0 = p1[sm_off + j * 2];
                let sm1 = p1[sm_off + j * 2 + 1];
                d_lo[j] = dj * ((sm0 & 0xF) as f32);
                d_hi[j] = dj * ((sm1 & 0xF) as f32);
                m_lo[j] = -mj * ((sm0 >> 4) as f32);
                m_hi[j] = -mj * ((sm1 >> 4) as f32);
            }
        }
        I8tcKind::Q3K => {
            let q_base = gid * 512;
            let h_base = gid * 256;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let q_off = q_base + lane * 16;
                let h_off = h_base + lane * 8;
                for j in 0..8 {
                    let qw = ld_u16(p0, q_off + j * 2);
                    let hm = p1[h_off + j];
                    for e in 0..4 {
                        let lo = ((qw >> (e * 2)) & 3) as i8 - if ((hm >> e) & 1) == 0 { 4 } else { 0 };
                        let hi = ((qw >> (8 + e * 2)) & 3) as i8 - if ((hm >> (e + 4)) & 1) == 0 { 4 } else { 0 };
                        q_lo[j][k0 + e] = lo;
                        q_hi[j][k0 + e] = hi;
                    }
                }
            }
            let p2b = p2.expect("Q3K requires p2");
            let sc_off = (gid * 8 + grp) * 16;
            let d_base = tot_g * 128;
            let d_off = d_base + ((sb * n_blks + nb) * 8 + grp) * 16;
            for j in 0..8 {
                let d = ld_f16(p2b, d_off + j * 2);
                d_lo[j] = d * (p2b[sc_off + j * 2] as i8 as f32);
                d_hi[j] = d * (p2b[sc_off + j * 2 + 1] as i8 as f32);
                m_lo[j] = 0.0;
                m_hi[j] = 0.0;
            }
        }
        I8tcKind::Iq3S | I8tcKind::Iq3Xxs | I8tcKind::Iq4Xs => {
            let q_base = gid * 1024;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let lo_off = q_base + lane * 16;
                let hi_off = q_base + (lane + 32) * 16;
                for j in 0..8 {
                    let w = if j < 4 { ld_u32(p0, lo_off + j * 4) } else { ld_u32(p0, hi_off + (j - 4) * 4) };
                    for e in 0..4 {
                        let b = (w >> (e * 8)) & 0xFF;
                        let n_lo = (b & 0xF) as usize;
                        let n_hi = (b >> 4) as usize;
                        let (vl, vh) = match kind {
                            I8tcKind::Iq3S => {
                                ((((n_lo << 1) + 0x71) ^ 0x80) as i8, (((n_hi << 1) + 0x71) ^ 0x80) as i8)
                            }
                            I8tcKind::Iq3Xxs => (IQ3XXS_LUT[n_lo], IQ3XXS_LUT[n_hi]),
                            _ => (IQ4NL_LUT[n_lo], IQ4NL_LUT[n_hi]),
                        };
                        q_lo[j][k0 + e] = vl;
                        q_hi[j][k0 + e] = vh;
                    }
                }
            }
            let sc_off = (gid * 8 + grp) * 8;
            let p2b = p2.expect("IQ3/IQ4XS requires p2");
            let d_off = ((sb * n_blks + nb) * 8 + grp) * 16;
            for j in 0..8 {
                let d = ld_f16(p2b, d_off + j * 2) * (p1[sc_off + j] as i8 as f32);
                d_lo[j] = d;
                d_hi[j] = d;
                m_lo[j] = 0.0;
                m_hi[j] = 0.0;
            }
        }
        I8tcKind::Iq2XxsQ4 | I8tcKind::Iq2Q4 => {
            let q_base = gid * 1024;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let lo_off = q_base + lane * 16;
                let hi_off = q_base + (lane + 32) * 16;
                for j in 0..8 {
                    let w = if j < 4 { ld_u32(p0, lo_off + j * 4) } else { ld_u32(p0, hi_off + (j - 4) * 4) };
                    for e in 0..4 {
                        let n_lo = ((w >> (e * 4)) & 0x7) as usize;
                        let n_hi = ((w >> (16 + e * 4)) & 0x7) as usize;
                        q_lo[j][k0 + e] = IQ2_LUT[n_lo];
                        q_hi[j][k0 + e] = IQ2_LUT[n_hi];
                    }
                }
            }
            let sc_off = (gid * 8 + grp) * 8;
            let p2b = p2.expect("IQ2 Q4 requires p2");
            let d_off = ((sb * n_blks + nb) * 8 + grp) * 16;
            for j in 0..8 {
                let dj = ld_f16(p2b, d_off + j * 2);
                let scp = p1[sc_off + j];
                if matches!(kind, I8tcKind::Iq2XxsQ4) {
                    let d = dj * (scp as f32);
                    d_lo[j] = d;
                    d_hi[j] = d;
                } else {
                    d_lo[j] = dj * ((1 + 2 * (scp & 0xF)) as f32);
                    d_hi[j] = dj * ((1 + 2 * (scp >> 4)) as f32);
                }
                m_lo[j] = 0.0;
                m_hi[j] = 0.0;
            }
        }
        I8tcKind::Iq1S | I8tcKind::Iq1M => {
            let m_base = gid * 512;
            let s_base = tot_g * 512 + gid * 256;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let m_off = m_base + lane * 16;
                let s_off = s_base + lane * 8;
                for j in 0..8 {
                    let mw = ld_u16(p0, m_off + j * 2);
                    let sw = p0[s_off + j];
                    for e in 0..4 {
                        let m0 = IQ1_MAG_LUT[((mw >> (e * 4)) & 3) as usize];
                        let m1 = IQ1_MAG_LUT[((mw >> (e * 4 + 2)) & 3) as usize];
                        q_lo[j][k0 + e] = if ((sw >> e) & 1) != 0 { -m0 } else { m0 };
                        q_hi[j][k0 + e] = if ((sw >> (e + 4)) & 1) != 0 { -m1 } else { m1 };
                    }
                }
            }
            let sc_off = (gid * 8 + grp) * 8;
            let p2b = p2.expect("IQ1 requires p2");
            let d_off = ((sb * n_blks + nb) * 8 + grp) * 16;
            for j in 0..8 {
                let dj = ld_f16(p2b, d_off + j * 2);
                let scp = p1[sc_off + j];
                if matches!(kind, I8tcKind::Iq1S) {
                    let d = dj * ((1 + 2 * (scp & 0xF)) as f32);
                    d_lo[j] = d;
                    d_hi[j] = d;
                } else {
                    d_lo[j] = dj * ((1 + 2 * (scp & 0xF)) as f32);
                    d_hi[j] = dj * ((1 + 2 * (scp >> 4)) as f32);
                }
                m_lo[j] = 0.0;
                m_hi[j] = 0.0;
            }
        }
        I8tcKind::Q4_0 | I8tcKind::Iq4Nl | I8tcKind::Mxfp4 => {
            let q_base = gid * 1024;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let lo_off = q_base + lane * 16;
                let hi_off = q_base + (lane + 32) * 16;
                for j in 0..8 {
                    let w = if j < 4 { ld_u32(p0, lo_off + j * 4) } else { ld_u32(p0, hi_off + (j - 4) * 4) };
                    for e in 0..4 {
                        let b = (w >> (e * 8)) & 0xFF;
                        let n_lo = (b & 0xF) as usize;
                        let n_hi = (b >> 4) as usize;
                        let (vl, vh) = match kind {
                            I8tcKind::Q4_0 => ((n_lo as i8) - 8, (n_hi as i8) - 8),
                            I8tcKind::Iq4Nl => (IQ4NL_LUT[n_lo], IQ4NL_LUT[n_hi]),
                            _ => (NVFP4_LUT[n_lo], NVFP4_LUT[n_hi]),
                        };
                        q_lo[j][k0 + e] = vl;
                        q_hi[j][k0 + e] = vh;
                    }
                }
            }
            if matches!(kind, I8tcKind::Mxfp4) {
                let s_off = (gid * 8 + grp) * 8;
                for j in 0..8 {
                    let d = i8_e8m0_half_cpu(p1[s_off + j]);
                    d_lo[j] = d;
                    d_hi[j] = d;
                    m_lo[j] = 0.0;
                    m_hi[j] = 0.0;
                }
            } else {
                let s_off = (gid * 8 + grp) * 16;
                for j in 0..8 {
                    let d = ld_f16(p1, s_off + j * 2);
                    d_lo[j] = d;
                    d_hi[j] = d;
                    m_lo[j] = 0.0;
                    m_hi[j] = 0.0;
                }
            }
        }
        I8tcKind::Nvfp4 => {
            let q_base = gid * 1024;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let lo_off = q_base + lane * 16;
                let hi_off = q_base + (lane + 32) * 16;
                for j in 0..8 {
                    let w = if j < 4 { ld_u32(p0, lo_off + j * 4) } else { ld_u32(p0, hi_off + (j - 4) * 4) };
                    for e in 0..4 {
                        let n_lo = ((w >> (e * 4)) & 0xF) as usize;
                        let n_hi = ((w >> (16 + e * 4)) & 0xF) as usize;
                        q_lo[j][k0 + e] = NVFP4_LUT[n_lo];
                        q_hi[j][k0 + e] = NVFP4_LUT[n_hi];
                    }
                }
            }
            let s_off = (gid * 8 + grp) * 16;
            for j in 0..8 {
                d_lo[j] = i8_ue4m3_half_cpu(p1[s_off + j * 2]);
                d_hi[j] = i8_ue4m3_half_cpu(p1[s_off + j * 2 + 1]);
                m_lo[j] = 0.0;
                m_hi[j] = 0.0;
            }
        }
        I8tcKind::Q2_0 => {
            let q_base = gid * 512;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let off = q_base + lane * 16;
                for j in 0..8 {
                    let qw = ld_u16(p0, off + j * 2);
                    for e in 0..4 {
                        q_lo[j][k0 + e] = Q2_0_LUT[((qw >> (e * 4)) & 3) as usize];
                        q_hi[j][k0 + e] = Q2_0_LUT[((qw >> (e * 4 + 2)) & 3) as usize];
                    }
                }
            }
            let d_off = (((kg >> 1) * n_blks + nb) * 8 + grp) * 16;
            for j in 0..8 {
                let d = ld_f16(p1, d_off + j * 2);
                d_lo[j] = d;
                d_hi[j] = d;
                m_lo[j] = 0.0;
                m_hi[j] = 0.0;
            }
        }
        I8tcKind::Q5_0 => {
            let q_base = gid * 1024;
            let h_base = tot_g * 1024 + gid * 256;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let lo_off = q_base + lane * 16;
                let hi_off = q_base + (lane + 32) * 16;
                let h_off = h_base + lane * 8;
                for j in 0..8 {
                    let w = if j < 4 { ld_u32(p0, lo_off + j * 4) } else { ld_u32(p0, hi_off + (j - 4) * 4) };
                    let h8 = p0[h_off + j];
                    for e in 0..4 {
                        let b = (w >> (e * 8)) & 0xFF;
                        let ql = ((b & 0xF) as u8 | (((h8 >> e) & 1) << 4)) as i8 - 16;
                        let qh = ((b >> 4) as u8 | (((h8 >> (e + 4)) & 1) << 4)) as i8 - 16;
                        q_lo[j][k0 + e] = ql;
                        q_hi[j][k0 + e] = qh;
                    }
                }
            }
            let d_off = (gid * 8 + grp) * 16;
            for j in 0..8 {
                let d = ld_f16(p1, d_off + j * 2);
                d_lo[j] = d;
                d_hi[j] = d;
                m_lo[j] = 0.0;
                m_hi[j] = 0.0;
            }
        }
        I8tcKind::Q5_1 => {
            let q_base = gid * 1024;
            let h_base = tot_g * 1024 + gid * 256;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let lo_off = q_base + lane * 16;
                let hi_off = q_base + (lane + 32) * 16;
                let h_off = h_base + lane * 8;
                for j in 0..8 {
                    let w = if j < 4 { ld_u32(p0, lo_off + j * 4) } else { ld_u32(p0, hi_off + (j - 4) * 4) };
                    let h8 = p0[h_off + j];
                    for e in 0..4 {
                        let b = (w >> (e * 8)) & 0xFF;
                        q_lo[j][k0 + e] = ((b & 0xF) as u8 | (((h8 >> e) & 1) << 4)) as i8;
                        q_hi[j][k0 + e] = ((b >> 4) as u8 | (((h8 >> (e + 4)) & 1) << 4)) as i8;
                    }
                }
            }
            let dm_off = (gid * 16 + grp * 2) * 16;
            for j in 0..8 {
                let d = ld_f16(p1, dm_off + j * 4);
                let mn = ld_f16(p1, dm_off + j * 4 + 2);
                d_lo[j] = d;
                d_hi[j] = d;
                m_lo[j] = mn;
                m_hi[j] = mn;
            }
        }
        I8tcKind::Q1_0 => {
            let q_base = gid * 256;
            for t in 0..4 {
                let lane = lane_base + t;
                let k0 = t * 4;
                let off = q_base + lane * 8;
                for j in 0..8 {
                    let qb = p0[off + j];
                    for e in 0..4 {
                        q_lo[j][k0 + e] = if ((qb >> e) & 1) != 0 { 1 } else { -1 };
                        q_hi[j][k0 + e] = if ((qb >> (e + 4)) & 1) != 0 { 1 } else { -1 };
                    }
                }
            }
            let d_off = (((kg >> 2) * n_blks + nb) * 8 + grp) * 16;
            for j in 0..8 {
                let d = ld_f16(p1, d_off + j * 2);
                d_lo[j] = d;
                d_hi[j] = d;
                m_lo[j] = 0.0;
                m_hi[j] = 0.0;
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_8rows_k32_scalar(
    q_lo: &[[i8; 16]; 8],
    q_hi: &[[i8; 16]; 8],
    d_lo: &[f32; 8],
    d_hi: &[f32; 8],
    m_lo: &[f32; 8],
    m_hi: &[f32; 8],
    has_min: bool,
    x_k: &[f32],
    acc: &mut [f32; 8],
) {
    let (sum_lo, sum_hi) = if has_min {
        let mut sl = 0.0f32;
        let mut sh = 0.0f32;
        for i in 0..16 {
            sl += x_k[i];
            sh += x_k[16 + i];
        }
        (sl, sh)
    } else {
        (0.0, 0.0)
    };
    for j in 0..8 {
        let mut dl = 0.0f32;
        let mut dh = 0.0f32;
        for i in 0..16 {
            dl += x_k[i] * (q_lo[j][i] as f32);
            dh += x_k[16 + i] * (q_hi[j][i] as f32);
        }
        let mut v = dl * d_lo[j] + dh * d_hi[j];
        if has_min {
            v += m_lo[j] * sum_lo + m_hi[j] * sum_hi;
        }
        acc[j] += v;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_8rows_k32_avx2(
    q_lo: &[[i8; 16]; 8],
    q_hi: &[[i8; 16]; 8],
    d_lo: &[f32; 8],
    d_hi: &[f32; 8],
    m_lo: &[f32; 8],
    m_hi: &[f32; 8],
    has_min: bool,
    x_k: &[f32],
    acc: &mut [f32; 8],
) {
    use std::arch::x86_64::*;
    let xp = x_k.as_ptr();
    let xl0 = _mm256_loadu_ps(xp);
    let xl1 = _mm256_loadu_ps(xp.add(8));
    let xh0 = _mm256_loadu_ps(xp.add(16));
    let xh1 = _mm256_loadu_ps(xp.add(24));
    let (sum_lo, sum_hi) =
        if has_min { (hsum256_ps(_mm256_add_ps(xl0, xl1)), hsum256_ps(_mm256_add_ps(xh0, xh1))) } else { (0.0, 0.0) };
    for j in 0..8 {
        let qlp = q_lo[j].as_ptr();
        let qhp = q_hi[j].as_ptr();
        let vl0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qlp as *const __m128i)));
        let vl1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qlp.add(8) as *const __m128i)));
        let vh0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qhp as *const __m128i)));
        let vh1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qhp.add(8) as *const __m128i)));
        let dl_v = _mm256_fmadd_ps(vl1, xl1, _mm256_mul_ps(vl0, xl0));
        let dh_v = _mm256_fmadd_ps(vh1, xh1, _mm256_mul_ps(vh0, xh0));
        let dl = hsum256_ps(dl_v);
        let dh = hsum256_ps(dh_v);
        let mut v = dl * d_lo[j] + dh * d_hi[j];
        if has_min {
            v += m_lo[j] * sum_lo + m_hi[j] * sum_hi;
        }
        acc[j] += v;
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_nb_grp_range(
    kind: I8tcKind,
    n_in: usize,
    n_out: usize,
    n_blks: usize,
    p0: &[u8],
    p1: &[u8],
    p2: Option<&[u8]>,
    xs: &[&[f32]],
    nb_start: usize,
    nb_end: usize,
    use_avx2: bool,
    out_ptrs: &[usize],
) {
    let k_grps = n_in / 32;
    let has_min = i8tc_kind_has_min(kind);
    let n_rows = xs.len();
    let mut q_lo = [[0i8; 16]; 8];
    let mut q_hi = [[0i8; 16]; 8];
    let mut d_lo = [0.0f32; 8];
    let mut d_hi = [0.0f32; 8];
    let mut m_lo = [0.0f32; 8];
    let mut m_hi = [0.0f32; 8];

    if n_rows == 1 {
        let x = xs[0];
        let y_ptr = out_ptrs[0] as *mut f32;
        for nb in nb_start..nb_end {
            let n0 = nb * 64;
            for grp in 0..8 {
                let mut acc = [0.0f32; 8];
                for kg in 0..k_grps {
                    decode_i8tc_tile_k32(
                        kind, p0, p1, p2, k_grps, n_blks, nb, grp, kg, &mut q_lo, &mut q_hi, &mut d_lo, &mut d_hi,
                        &mut m_lo, &mut m_hi,
                    );
                    let x_k = &x[kg * 32..kg * 32 + 32];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: guarded by runtime AVX2+FMA feature detection; x_k.len() == 32.
                        unsafe {
                            dot_8rows_k32_avx2(&q_lo, &q_hi, &d_lo, &d_hi, &m_lo, &m_hi, has_min, x_k, &mut acc);
                        }
                        continue;
                    }
                    let _ = use_avx2;
                    dot_8rows_k32_scalar(&q_lo, &q_hi, &d_lo, &d_hi, &m_lo, &m_hi, has_min, x_k, &mut acc);
                }
                for j in 0..8 {
                    let row = n0 + j * 8 + grp;
                    if row < n_out {
                        // SAFETY: each worker owns a disjoint `[nb_start, nb_end)` range; `y.len() >= n_out`.
                        unsafe {
                            *y_ptr.add(row) = acc[j];
                        }
                    }
                }
            }
        }
        return;
    }

    let mut accs_stack = [[0.0f32; 8]; 8];
    let mut accs_vec = Vec::new();
    let accs: &mut [[f32; 8]] = if n_rows <= accs_stack.len() {
        &mut accs_stack[..n_rows]
    } else {
        accs_vec.resize(n_rows, [0.0f32; 8]);
        &mut accs_vec
    };

    for nb in nb_start..nb_end {
        let n0 = nb * 64;
        for grp in 0..8 {
            accs.fill([0.0f32; 8]);
            for kg in 0..k_grps {
                decode_i8tc_tile_k32(
                    kind, p0, p1, p2, k_grps, n_blks, nb, grp, kg, &mut q_lo, &mut q_hi, &mut d_lo, &mut d_hi,
                    &mut m_lo, &mut m_hi,
                );
                let k_off = kg * 32;
                for (r, x) in xs.iter().enumerate() {
                    let x_k = &x[k_off..k_off + 32];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: guarded by runtime AVX2+FMA feature detection; x_k.len() == 32.
                        unsafe {
                            dot_8rows_k32_avx2(&q_lo, &q_hi, &d_lo, &d_hi, &m_lo, &m_hi, has_min, x_k, &mut accs[r]);
                        }
                        continue;
                    }
                    let _ = use_avx2;
                    dot_8rows_k32_scalar(&q_lo, &q_hi, &d_lo, &d_hi, &m_lo, &m_hi, has_min, x_k, &mut accs[r]);
                }
            }
            for (r, &raw_ptr) in out_ptrs.iter().enumerate() {
                let y_ptr = raw_ptr as *mut f32;
                for j in 0..8 {
                    let row = n0 + j * 8 + grp;
                    if row < n_out {
                        // SAFETY: each worker owns a disjoint `[nb_start, nb_end)` range, so `row`
                        // indices written by distinct threads are strictly disjoint; `y.len() >= n_out`.
                        unsafe {
                            *y_ptr.add(row) = accs[r][j];
                        }
                    }
                }
            }
        }
    }
}

/// Zero-copy parallel AVX2/FMA CPU matvec over canonical `(p0, p1, p2)` host planes for a batch
/// of input rows sharing the same weight matrix.
#[allow(clippy::too_many_arguments)]
pub fn cpu_matvec_planes_batch(
    kind: I8tcKind,
    n_in: usize,
    n_out: usize,
    p0: &[u8],
    p1: &[u8],
    p2: Option<&[u8]>,
    xs: &[&[f32]],
    ys: &mut [&mut [f32]],
) -> Result<()> {
    if xs.len() != ys.len() {
        bail!("cpu_matvec_planes_batch: xs/ys length mismatch ({} vs {})", xs.len(), ys.len());
    }
    if xs.is_empty() || n_out == 0 {
        return Ok(());
    }
    if !n_in.is_multiple_of(32) {
        bail!("cpu_matvec_planes_batch: n_in={n_in} must be a multiple of 32");
    }
    if matches!(
        kind,
        I8tcKind::Q4K
            | I8tcKind::Q5K
            | I8tcKind::Q6K
            | I8tcKind::Q2K
            | I8tcKind::Q3K
            | I8tcKind::Iq3S
            | I8tcKind::Iq3Xxs
            | I8tcKind::Iq4Xs
            | I8tcKind::Iq2XxsQ4
            | I8tcKind::Iq2Q4
            | I8tcKind::Iq1S
            | I8tcKind::Iq1M
    ) && !n_in.is_multiple_of(256)
    {
        bail!("cpu_matvec_planes_batch: {kind:?} requires n_in={n_in} multiple of 256");
    }
    if matches!(kind, I8tcKind::Q2_0) && !n_in.is_multiple_of(64) {
        bail!("cpu_matvec_planes_batch: Q2_0 requires n_in={n_in} multiple of 64");
    }
    if matches!(kind, I8tcKind::Q1_0) && !n_in.is_multiple_of(128) {
        bail!("cpu_matvec_planes_batch: Q1_0 requires n_in={n_in} multiple of 128");
    }
    for (r, x) in xs.iter().enumerate() {
        if x.len() < n_in {
            bail!("cpu_matvec_planes_batch: x[{r}].len()={} < n_in={n_in}", x.len());
        }
    }
    for (r, y) in ys.iter().enumerate() {
        if y.len() < n_out {
            bail!("cpu_matvec_planes_batch: y[{r}].len()={} < n_out={n_out}", y.len());
        }
    }
    let n_pad = n_out.div_ceil(64) * 64;
    let n_blks = n_pad / 64;
    let (need0, need1, need2) = i8tc_plane_min_bytes(kind, n_in, n_pad);
    if p0.len() < need0 {
        bail!("cpu_matvec_planes_batch: {kind:?} p0 len {} < required {need0}", p0.len());
    }
    if p1.len() < need1 {
        bail!("cpu_matvec_planes_batch: {kind:?} p1 len {} < required {need1}", p1.len());
    }
    if need2 > 0 {
        let p2_len = p2.map_or(0, <[u8]>::len);
        if p2_len < need2 {
            bail!("cpu_matvec_planes_batch: {kind:?} p2 len {p2_len} < required {need2}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let mut out_ptrs_stack = [0usize; 8];
    let mut out_ptrs_vec = Vec::new();
    let out_ptrs: &[usize] = if ys.len() <= out_ptrs_stack.len() {
        for (dst, y) in out_ptrs_stack.iter_mut().zip(ys.iter_mut()) {
            *dst = y.as_mut_ptr() as usize;
        }
        &out_ptrs_stack[..ys.len()]
    } else {
        out_ptrs_vec.extend(ys.iter_mut().map(|y| y.as_mut_ptr() as usize));
        &out_ptrs_vec
    };
    if moe_cpu_threads() <= 1 || n_blks <= 1 {
        compute_nb_grp_range(kind, n_in, n_out, n_blks, p0, p1, p2, xs, 0, n_blks, use_avx2, out_ptrs);
        return Ok(());
    }

    CpuMoePool::global().parallel_for(n_blks, |nb_start, nb_end| {
        compute_nb_grp_range(kind, n_in, n_out, n_blks, p0, p1, p2, xs, nb_start, nb_end, use_avx2, out_ptrs);
    });
    Ok(())
}

/// Zero-copy parallel AVX2/FMA CPU matvec `y[0..n_out] = W * x[0..n_in]` over canonical `(p0, p1, p2)`
/// host planes matching `tllm_int8_marlin.cu` bit-for-bit for all 21 [`I8tcKind`] variants.
#[allow(clippy::too_many_arguments)]
pub fn cpu_matvec_planes(
    kind: I8tcKind,
    n_in: usize,
    n_out: usize,
    p0: &[u8],
    p1: &[u8],
    p2: Option<&[u8]>,
    x: &[f32],
    y: &mut [f32],
) -> Result<()> {
    let xs = [x];
    let mut ys = [y];
    cpu_matvec_planes_batch(kind, n_in, n_out, p0, p1, p2, &xs, &mut ys)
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

    #[test]
    fn stochastic_rounding_prevents_small_share_starvation() {
        // DeepSeek-V4.1 case: 6 misses * 0.15 share = 0.90 (< 1.0 would floor-truncate to 0 forever!).
        let mut rng = DEFAULT_ADMISSION_RNG_SEED;
        let trials = 2000;
        let mut total_admitted = 0usize;
        for _ in 0..trials {
            let n = admission_count(0.15, 6, &mut rng);
            assert!(n == 0 || n == 1);
            total_admitted += n;
        }
        let mean = total_admitted as f64 / trials as f64;
        assert!(mean > 0.80 && mean < 0.98, "expected mean ~0.90, got {mean:.4}");

        // Deterministic replay with the same seed.
        let mut r1 = 42u64;
        let mut r2 = 42u64;
        let s1: Vec<usize> = (0..32).map(|_| stochastic_round_admissions(0.37, &mut r1)).collect();
        let s2: Vec<usize> = (0..32).map(|_| stochastic_round_admissions(0.37, &mut r2)).collect();
        assert_eq!(s1, s2);

        // Edge cases: zero, negative, NaN, and exact integers.
        assert_eq!(stochastic_round_admissions(0.0, &mut r1), 0);
        assert_eq!(stochastic_round_admissions(-1.5, &mut r1), 0);
        assert_eq!(stochastic_round_admissions(f64::NAN, &mut r1), 0);
        assert_eq!(stochastic_round_admissions(3.0, &mut r1), 3);

        // SlotTracker::plan_step_with_share respects gpu_only safety override.
        let mut tr_gpu = SlotTracker::new(8, 2, TieredSlotPolicy { gpu_only: true, ..Default::default() });
        let p_gpu = tr_gpu.plan_step_with_share(&[0, 1], 0.0);
        assert_eq!(p_gpu.load.len(), 2);
        assert!(p_gpu.cpu_fallback.is_empty());

        // With gpu_only: false and share: 0.0, misses go straight to cpu_fallback.
        let mut tr_hyb = SlotTracker::new(8, 2, TieredSlotPolicy { gpu_only: false, ..Default::default() });
        let p_hyb = tr_hyb.plan_step_with_share(&[0, 1, 2], 0.0);
        assert!(p_hyb.load.is_empty());
        assert_eq!(p_hyb.cpu_fallback, vec![0, 1, 2]);
    }

    #[test]
    fn dynamic_eviction_params_scales_with_cpu_to_link_ratio() {
        // Unprobed or slow CPU (< 1.6x link) keeps base margin 0.0 and decay 0.70.
        assert_eq!(dynamic_eviction_params(0.0, 20.0), (0.0, 0.70));
        assert_eq!(dynamic_eviction_params(20.0, 0.0), (0.0, 0.70));
        assert_eq!(dynamic_eviction_params(30.0, 20.0), (0.0, 0.70)); // ratio = 1.50

        // Threshold ratio = 1.6: round(1.2 * 1.6) = round(1.92) = 2.0, decay = 0.85.
        assert_eq!(dynamic_eviction_params(16.0, 10.0), (2.0, 0.85));
        // High ratio = 4.0: round(1.2 * 4.0) = round(4.8) = 5.0, decay = 0.85.
        assert_eq!(dynamic_eviction_params(40.0, 10.0), (5.0, 0.85));
        // Exact tie-floor check: max(2.0, ...) guarantees >= 2.0 above threshold.
        assert_eq!(dynamic_eviction_params(1.61, 1.0), (2.0, 0.85));
    }

    #[test]
    fn hybrid_share_controller_steps_quantized_and_preserves_gpu_only() {
        // target = clamp(round(link / (link + 2.25 * R) * 20) / 20, 0.10, share_max)
        assert!((HybridShareController::target_share(12.0, 0.0, 0.80) - 0.80).abs() < 1e-12);
        assert!((HybridShareController::target_share(12.0, 12.0, 1.0) - 0.30).abs() < 1e-12);
        assert!((HybridShareController::target_share(10.0, 1000.0, 1.0) - 0.10).abs() < 1e-12);
        assert!((HybridShareController::target_share(0.0, 50.0, 0.65) - 0.65).abs() < 1e-12);

        // Step down by exactly -0.05 per update while gpu_only defaults to true.
        let mut ctrl = HybridShareController::new(10.0, 0.50, true);
        assert!(ctrl.gpu_only);
        assert_eq!(ctrl.admissions_for_misses(10), 10);
        ctrl.observe_cpu_bw(40.0); // ratio = 4.0 -> fr_mg = 5.0, decay = 0.85, target = 0.10
        assert_eq!(ctrl.fr_mg, 5.0);
        assert_eq!(ctrl.decay, 0.85);
        assert!((ctrl.share - 0.45).abs() < 1e-12);
        ctrl.observe_cpu_bw(40.0);
        assert!((ctrl.share - 0.40).abs() < 1e-12);
        // gpu_only still keeps admissions at 100% until opted out.
        assert_eq!(ctrl.admissions_for_misses(10), 10);

        // Opting out applies dynamic (fr_mg, decay) to policy and enables stochastic admission.
        let mut pol = TieredSlotPolicy::default();
        ctrl.apply_to_policy(&mut pol);
        assert_eq!(pol.decay, DEFAULT_DECAY); // untouched while gpu_only == true
        ctrl.gpu_only = false;
        ctrl.apply_to_policy(&mut pol);
        assert_eq!(pol.decay, 0.85);
        assert_eq!(pol.margin, 5.0);
    }

    #[test]
    fn order_misses_for_fetch_prioritizes_sharing_promotion_and_small_blobs() {
        let mut misses = vec![
            MissFetchCandidate { eid: 10, token_count: 1, promotes_permanent: false, blob_bytes: 512 },
            MissFetchCandidate { eid: 11, token_count: 1, promotes_permanent: false, blob_bytes: 128 },
            MissFetchCandidate { eid: 12, token_count: 1, promotes_permanent: true, blob_bytes: 1024 },
            MissFetchCandidate { eid: 13, token_count: 3, promotes_permanent: false, blob_bytes: 2048 },
            MissFetchCandidate { eid: 14, token_count: 3, promotes_permanent: true, blob_bytes: 4096 },
            MissFetchCandidate { eid: 15, token_count: 1, promotes_permanent: true, blob_bytes: 256 },
        ];
        order_misses_for_fetch(&mut misses);
        let ordered: Vec<usize> = misses.iter().map(|m| m.eid).collect();
        // (token_count=3, perm=true), (token_count=3, perm=false),
        // (token_count=1, perm=true, bytes=256), (token_count=1, perm=true, bytes=1024),
        // (token_count=1, perm=false, bytes=128), (token_count=1, perm=false, bytes=512).
        assert_eq!(ordered, vec![14, 13, 15, 12, 11, 10]);
    }

    #[test]
    fn meminfo_parser_and_hugepage_headroom_check() {
        let sample = "MemTotal:       65536000 kB\nMemFree:        12345678 kB\nMemAvailable:   32768000 kB\n";
        assert_eq!(parse_mem_available_bytes(sample), Some(32_768_000 * 1024));
        assert_eq!(parse_mem_available_bytes("MemTotal: 1024 kB\n"), None);

        let len = 4 * 1024 * 1024 * 1024usize; // 4 GiB
        let gib = 1024 * 1024 * 1024usize;
        assert!(!should_advise_hugepage(len, None));
        assert!(!should_advise_hugepage(len, Some(11 * gib)));
        assert!(should_advise_hugepage(len, Some(12 * gib)));
    }

    fn ref_put_f16(buf: &mut [u8], off: usize, v: f32) {
        let b = half::f16::from_f32(v).to_le_bytes();
        buf[off] = b[0];
        buf[off + 1] = b[1];
    }

    fn ref_put_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn ref_put_u16(buf: &mut [u8], off: usize, v: u16) {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }

    fn build_synthetic_i8tc(
        kind: I8tcKind,
        n_in: usize,
        n_out: usize,
    ) -> (Vec<u8>, Vec<u8>, Option<Vec<u8>>, Vec<f32>) {
        let n_pad = n_out.div_ceil(64) * 64;
        let n_blks = n_pad / 64;
        let k_grps = n_in / 32;
        let tot_g = k_grps * n_blks;
        let (b0, b1, b2) = i8tc_plane_min_bytes(kind, n_in, n_pad);
        let mut p0 = vec![0u8; b0];
        let mut p1 = vec![0u8; b1];
        let mut p2 = (b2 > 0).then(|| vec![0u8; b2]);
        let mut w_ref = vec![0.0f32; n_out * n_in];

        let mut rng = 0x1234_5678_9ABC_DEF0u64 ^ (kind as u64).wrapping_mul(0x9E37_79B9);
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for nb in 0..n_blks {
            let n0 = nb * 64;
            for grp in 0..8 {
                for sb in 0..(n_in / 256) {
                    let mut d_sb = [0.0f32; 8];
                    let mut m_sb = [0.0f32; 8];
                    for j in 0..8 {
                        let row = n0 + j * 8 + grp;
                        if row < n_out {
                            d_sb[j] = ((next_u64() % 17) as f32 - 8.0) * 0.03125;
                            if d_sb[j] == 0.0 {
                                d_sb[j] = 0.0625;
                            }
                            m_sb[j] = ((next_u64() % 11) as f32 - 5.0) * 0.015625;
                        }
                    }
                    // Write per-superblock plane if applicable.
                    if let Some(ref mut p2b) = p2 {
                        match kind {
                            I8tcKind::Q4K | I8tcKind::Q5K | I8tcKind::Q2K => {
                                let off = ((sb * n_blks + nb) * 16 + grp * 2) * 16;
                                for j in 0..8 {
                                    ref_put_f16(p2b, off + j * 2, d_sb[j]);
                                    ref_put_f16(p2b, off + 16 + j * 2, m_sb[j]);
                                }
                            }
                            I8tcKind::Q3K => {
                                let off = tot_g * 128 + ((sb * n_blks + nb) * 8 + grp) * 16;
                                for j in 0..8 {
                                    ref_put_f16(p2b, off + j * 2, d_sb[j]);
                                }
                            }
                            I8tcKind::Q6K
                            | I8tcKind::Iq3S
                            | I8tcKind::Iq3Xxs
                            | I8tcKind::Iq4Xs
                            | I8tcKind::Iq2XxsQ4
                            | I8tcKind::Iq2Q4
                            | I8tcKind::Iq1S
                            | I8tcKind::Iq1M => {
                                let off = ((sb * n_blks + nb) * 8 + grp) * 16;
                                for j in 0..8 {
                                    ref_put_f16(p2b, off + j * 2, d_sb[j]);
                                }
                            }
                            _ => {}
                        }
                    }

                    for ib in 0..8 {
                        let kg = sb * 8 + ib;
                        let gid = kg * n_blks + nb;
                        let k_base = kg * 32;
                        for j in 0..8 {
                            let row = n0 + j * 8 + grp;
                            let d_use = half::f16::from_f32(d_sb[j]).to_f32();
                            let m_use = half::f16::from_f32(m_sb[j]).to_f32();
                            match kind {
                                I8tcKind::Q8_0 => {
                                    let d = half::f16::from_f32(((next_u64() % 9) as f32 + 1.0) * 0.015625).to_f32();
                                    ref_put_f16(&mut p1, (gid * 8 + grp) * 16 + j * 2, d);
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let off = gid * 2048 + (lane + (j / 2) * 32) * 16 + (j % 2) * 8;
                                        for e in 0..4 {
                                            let ql = ((next_u64() % 255) as i32 - 127) as i8;
                                            let qh = ((next_u64() % 255) as i32 - 127) as i8;
                                            p0[off + e] = ql as u8;
                                            p0[off + 4 + e] = qh as u8;
                                            if row < n_out {
                                                w_ref[row * n_in + k_base + t * 4 + e] = d * (ql as f32);
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] = d * (qh as f32);
                                            }
                                        }
                                    }
                                }
                                I8tcKind::Q4K | I8tcKind::Q5K => {
                                    let su = (next_u64() % 64) as u8;
                                    let mu = (next_u64() % 64) as u8;
                                    let sm_off = (gid * 8 + grp) * 16;
                                    p1[sm_off + j] = su;
                                    p1[sm_off + 8 + j] = mu;
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let q_off = gid * 1024 + (lane + (j / 4) * 32) * 16 + (j % 4) * 4;
                                        let h_off = tot_g * 1024 + gid * 256 + lane * 8 + j;
                                        let mut w = 0u32;
                                        let mut h8 = 0u8;
                                        for e in 0..4 {
                                            let lo4 = (next_u64() & 0xF) as u8;
                                            let hi4 = (next_u64() & 0xF) as u8;
                                            w |= ((lo4 | (hi4 << 4)) as u32) << (e * 8);
                                            let (ql, qh) = if matches!(kind, I8tcKind::Q5K) {
                                                let bl = (next_u64() & 1) as u8;
                                                let bh = (next_u64() & 1) as u8;
                                                h8 |= (bl << e) | (bh << (e + 4));
                                                ((lo4 | (bl << 4)) as f32, (hi4 | (bh << 4)) as f32)
                                            } else {
                                                (lo4 as f32, hi4 as f32)
                                            };
                                            if row < n_out {
                                                w_ref[row * n_in + k_base + t * 4 + e] =
                                                    d_use * (su as f32) * ql - m_use * (mu as f32);
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] =
                                                    d_use * (su as f32) * qh - m_use * (mu as f32);
                                            }
                                        }
                                        ref_put_u32(&mut p0, q_off, w);
                                        if matches!(kind, I8tcKind::Q5K) {
                                            p0[h_off] = h8;
                                        }
                                    }
                                }
                                I8tcKind::Q6K => {
                                    let sc0 = ((next_u64() % 63) as i32 - 31) as i8;
                                    let sc1 = ((next_u64() % 63) as i32 - 31) as i8;
                                    let sc_off = (gid * 8 + grp) * 16;
                                    p1[sc_off + j * 2] = sc0 as u8;
                                    p1[sc_off + j * 2 + 1] = sc1 as u8;
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let q_off = gid * 1024 + (lane + (j / 4) * 32) * 16 + (j % 4) * 4;
                                        let h_off = tot_g * 1024 + gid * 512 + lane * 16 + j * 2;
                                        let mut w = 0u32;
                                        let mut h16 = 0u16;
                                        for e in 0..4 {
                                            let lo4 = (next_u64() & 0xF) as u8;
                                            let hi4 = (next_u64() & 0xF) as u8;
                                            let hl = (next_u64() & 3) as u16;
                                            let hh = (next_u64() & 3) as u16;
                                            w |= ((lo4 | (hi4 << 4)) as u32) << (e * 8);
                                            h16 |= (hl << (e * 2)) | (hh << (8 + e * 2));
                                            if row < n_out {
                                                let ql = (lo4 as i32 | ((hl as i32) << 4)) - 32;
                                                let qh = (hi4 as i32 | ((hh as i32) << 4)) - 32;
                                                w_ref[row * n_in + k_base + t * 4 + e] =
                                                    d_use * (sc0 as f32) * (ql as f32);
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] =
                                                    d_use * (sc1 as f32) * (qh as f32);
                                            }
                                        }
                                        ref_put_u32(&mut p0, q_off, w);
                                        ref_put_u16(&mut p0, h_off, h16);
                                    }
                                }
                                I8tcKind::Q2K => {
                                    let sm0 = (next_u64() & 0xFF) as u8;
                                    let sm1 = (next_u64() & 0xFF) as u8;
                                    let sm_off = (gid * 8 + grp) * 16;
                                    p1[sm_off + j * 2] = sm0;
                                    p1[sm_off + j * 2 + 1] = sm1;
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let mut qw = 0u16;
                                        for e in 0..4 {
                                            let ql = (next_u64() & 3) as u16;
                                            let qh = (next_u64() & 3) as u16;
                                            qw |= (ql << (e * 2)) | (qh << (8 + e * 2));
                                            if row < n_out {
                                                w_ref[row * n_in + k_base + t * 4 + e] =
                                                    d_use * ((sm0 & 0xF) as f32) * (ql as f32)
                                                        - m_use * ((sm0 >> 4) as f32);
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] =
                                                    d_use * ((sm1 & 0xF) as f32) * (qh as f32)
                                                        - m_use * ((sm1 >> 4) as f32);
                                            }
                                        }
                                        ref_put_u16(&mut p0, gid * 512 + lane * 16 + j * 2, qw);
                                    }
                                }
                                I8tcKind::Q3K => {
                                    let sc0 = ((next_u64() % 63) as i32 - 31) as i8;
                                    let sc1 = ((next_u64() % 63) as i32 - 31) as i8;
                                    let p2b = p2.as_mut().unwrap();
                                    let sc_off = (gid * 8 + grp) * 16;
                                    p2b[sc_off + j * 2] = sc0 as u8;
                                    p2b[sc_off + j * 2 + 1] = sc1 as u8;
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let mut qw = 0u16;
                                        let mut hm = 0u8;
                                        for e in 0..4 {
                                            let ql = (next_u64() & 3) as u16;
                                            let qh = (next_u64() & 3) as u16;
                                            let bl = (next_u64() & 1) as u8;
                                            let bh = (next_u64() & 1) as u8;
                                            qw |= (ql << (e * 2)) | (qh << (8 + e * 2));
                                            hm |= (bl << e) | (bh << (e + 4));
                                            if row < n_out {
                                                let vl = ql as i32 - if bl == 0 { 4 } else { 0 };
                                                let vh = qh as i32 - if bh == 0 { 4 } else { 0 };
                                                w_ref[row * n_in + k_base + t * 4 + e] =
                                                    d_use * (sc0 as f32) * (vl as f32);
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] =
                                                    d_use * (sc1 as f32) * (vh as f32);
                                            }
                                        }
                                        ref_put_u16(&mut p0, gid * 512 + lane * 16 + j * 2, qw);
                                        p1[gid * 256 + lane * 8 + j] = hm;
                                    }
                                }
                                I8tcKind::Iq3S | I8tcKind::Iq3Xxs | I8tcKind::Iq4Xs => {
                                    let sc = ((next_u64() % 31) as i32 - 15) as i8;
                                    p1[(gid * 8 + grp) * 8 + j] = sc as u8;
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let q_off = gid * 1024 + (lane + (j / 4) * 32) * 16 + (j % 4) * 4;
                                        let mut w = 0u32;
                                        for e in 0..4 {
                                            let nl = (next_u64() & 0xF) as usize;
                                            let nh = (next_u64() & 0xF) as usize;
                                            w |= ((nl | (nh << 4)) as u32) << (e * 8);
                                            let (vl, vh) = match kind {
                                                I8tcKind::Iq3S => (
                                                    (((nl << 1) + 0x71) ^ 0x80) as i8,
                                                    (((nh << 1) + 0x71) ^ 0x80) as i8,
                                                ),
                                                I8tcKind::Iq3Xxs => (IQ3XXS_LUT[nl], IQ3XXS_LUT[nh]),
                                                _ => (IQ4NL_LUT[nl], IQ4NL_LUT[nh]),
                                            };
                                            if row < n_out {
                                                w_ref[row * n_in + k_base + t * 4 + e] =
                                                    d_use * (sc as f32) * (vl as f32);
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] =
                                                    d_use * (sc as f32) * (vh as f32);
                                            }
                                        }
                                        ref_put_u32(&mut p0, q_off, w);
                                    }
                                }
                                I8tcKind::Iq2XxsQ4 | I8tcKind::Iq2Q4 => {
                                    let scp = if matches!(kind, I8tcKind::Iq2XxsQ4) {
                                        (1 + 2 * (next_u64() % 16)) as u8
                                    } else {
                                        (((next_u64() % 16) << 4) | (next_u64() % 16)) as u8
                                    };
                                    p1[(gid * 8 + grp) * 8 + j] = scp;
                                    let (sl, sh) = if matches!(kind, I8tcKind::Iq2XxsQ4) {
                                        (scp as f32, scp as f32)
                                    } else {
                                        ((1 + 2 * (scp & 0xF)) as f32, (1 + 2 * (scp >> 4)) as f32)
                                    };
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let q_off = gid * 1024 + (lane + (j / 4) * 32) * 16 + (j % 4) * 4;
                                        let mut lo = 0u32;
                                        let mut hi = 0u32;
                                        for e in 0..4 {
                                            let nl = (next_u64() % 6) as usize;
                                            let nh = (next_u64() % 6) as usize;
                                            lo |= (nl as u32) << (e * 4);
                                            hi |= (nh as u32) << (e * 4);
                                            if row < n_out {
                                                w_ref[row * n_in + k_base + t * 4 + e] =
                                                    d_use * sl * (IQ2_LUT[nl] as f32);
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] =
                                                    d_use * sh * (IQ2_LUT[nh] as f32);
                                            }
                                        }
                                        ref_put_u32(&mut p0, q_off, lo | (hi << 16));
                                    }
                                }
                                I8tcKind::Iq1S | I8tcKind::Iq1M => {
                                    let s0 = (next_u64() % 8) as u8;
                                    let s1 = if matches!(kind, I8tcKind::Iq1S) { s0 } else { (next_u64() % 8) as u8 };
                                    p1[(gid * 8 + grp) * 8 + j] = s0 | (s1 << 4);
                                    let sl = (1 + 2 * s0) as f32;
                                    let sh = (1 + 2 * s1) as f32;
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let mut mw = 0u16;
                                        let mut sw = 0u8;
                                        for e in 0..4 {
                                            let ml = (next_u64() % 3) as usize;
                                            let mh = (next_u64() % 3) as usize;
                                            let sgl = (next_u64() & 1) as u8;
                                            let sgh = (next_u64() & 1) as u8;
                                            mw |= ((ml as u16) << (e * 4)) | ((mh as u16) << (e * 4 + 2));
                                            sw |= (sgl << e) | (sgh << (e + 4));
                                            let vl = if sgl != 0 { -IQ1_MAG_LUT[ml] } else { IQ1_MAG_LUT[ml] };
                                            let vh = if sgh != 0 { -IQ1_MAG_LUT[mh] } else { IQ1_MAG_LUT[mh] };
                                            if row < n_out {
                                                w_ref[row * n_in + k_base + t * 4 + e] = d_use * sl * (vl as f32);
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] = d_use * sh * (vh as f32);
                                            }
                                        }
                                        ref_put_u16(&mut p0, gid * 512 + lane * 16 + j * 2, mw);
                                        p0[tot_g * 512 + gid * 256 + lane * 8 + j] = sw;
                                    }
                                }
                                I8tcKind::Q4_0 | I8tcKind::Iq4Nl | I8tcKind::Mxfp4 => {
                                    let d = if matches!(kind, I8tcKind::Mxfp4) {
                                        let e = (next_u64() % 10 + 122) as u8;
                                        p1[(gid * 8 + grp) * 8 + j] = e;
                                        i8_e8m0_half_cpu(e)
                                    } else {
                                        let dv =
                                            half::f16::from_f32(((next_u64() % 9) as f32 + 1.0) * 0.03125).to_f32();
                                        ref_put_f16(&mut p1, (gid * 8 + grp) * 16 + j * 2, dv);
                                        dv
                                    };
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let q_off = gid * 1024 + (lane + (j / 4) * 32) * 16 + (j % 4) * 4;
                                        let mut w = 0u32;
                                        for e in 0..4 {
                                            let nl = (next_u64() & 0xF) as usize;
                                            let nh = (next_u64() & 0xF) as usize;
                                            w |= ((nl | (nh << 4)) as u32) << (e * 8);
                                            let (vl, vh) = match kind {
                                                I8tcKind::Q4_0 => ((nl as i8) - 8, (nh as i8) - 8),
                                                I8tcKind::Iq4Nl => (IQ4NL_LUT[nl], IQ4NL_LUT[nh]),
                                                _ => (NVFP4_LUT[nl], NVFP4_LUT[nh]),
                                            };
                                            if row < n_out {
                                                w_ref[row * n_in + k_base + t * 4 + e] = d * (vl as f32);
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] = d * (vh as f32);
                                            }
                                        }
                                        ref_put_u32(&mut p0, q_off, w);
                                    }
                                }
                                I8tcKind::Nvfp4 => {
                                    let slb = (next_u64() % 120 + 1) as u8;
                                    let shb = (next_u64() % 120 + 1) as u8;
                                    let s_off = (gid * 8 + grp) * 16;
                                    p1[s_off + j * 2] = slb;
                                    p1[s_off + j * 2 + 1] = shb;
                                    let sl = i8_ue4m3_half_cpu(slb);
                                    let sh = i8_ue4m3_half_cpu(shb);
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let q_off = gid * 1024 + (lane + (j / 4) * 32) * 16 + (j % 4) * 4;
                                        let mut lo = 0u32;
                                        let mut hi = 0u32;
                                        for e in 0..4 {
                                            let nl = (next_u64() & 0xF) as usize;
                                            let nh = (next_u64() & 0xF) as usize;
                                            lo |= (nl as u32) << (e * 4);
                                            hi |= (nh as u32) << (e * 4);
                                            if row < n_out {
                                                w_ref[row * n_in + k_base + t * 4 + e] = sl * (NVFP4_LUT[nl] as f32);
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] =
                                                    sh * (NVFP4_LUT[nh] as f32);
                                            }
                                        }
                                        ref_put_u32(&mut p0, q_off, lo | (hi << 16));
                                    }
                                }
                                I8tcKind::Q2_0 => {
                                    let d_off = (((kg >> 1) * n_blks + nb) * 8 + grp) * 16 + j * 2;
                                    let d = if (kg & 1) == 0 {
                                        let dv = half::f16::from_f32(((next_u64() % 9) as f32 + 1.0) * 0.0625).to_f32();
                                        ref_put_f16(&mut p1, d_off, dv);
                                        dv
                                    } else {
                                        ld_f16(&p1, d_off)
                                    };
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let mut qw = 0u16;
                                        for e in 0..4 {
                                            let nl = (next_u64() & 3) as usize;
                                            let nh = (next_u64() & 3) as usize;
                                            qw |= ((nl as u16) << (e * 4)) | ((nh as u16) << (e * 4 + 2));
                                            if row < n_out {
                                                w_ref[row * n_in + k_base + t * 4 + e] = d * (Q2_0_LUT[nl] as f32);
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] = d * (Q2_0_LUT[nh] as f32);
                                            }
                                        }
                                        ref_put_u16(&mut p0, gid * 512 + lane * 16 + j * 2, qw);
                                    }
                                }
                                I8tcKind::Q5_0 | I8tcKind::Q5_1 => {
                                    let (d, mn) = if matches!(kind, I8tcKind::Q5_0) {
                                        let dv =
                                            half::f16::from_f32(((next_u64() % 9) as f32 + 1.0) * 0.03125).to_f32();
                                        ref_put_f16(&mut p1, (gid * 8 + grp) * 16 + j * 2, dv);
                                        (dv, 0.0f32)
                                    } else {
                                        let dv =
                                            half::f16::from_f32(((next_u64() % 9) as f32 + 1.0) * 0.03125).to_f32();
                                        let mv = half::f16::from_f32(((next_u64() % 9) as f32 - 4.0) * 0.0625).to_f32();
                                        let dm_off = (gid * 16 + grp * 2) * 16 + j * 4;
                                        ref_put_f16(&mut p1, dm_off, dv);
                                        ref_put_f16(&mut p1, dm_off + 2, mv);
                                        (dv, mv)
                                    };
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let q_off = gid * 1024 + (lane + (j / 4) * 32) * 16 + (j % 4) * 4;
                                        let h_off = tot_g * 1024 + gid * 256 + lane * 8 + j;
                                        let mut w = 0u32;
                                        let mut h8 = 0u8;
                                        for e in 0..4 {
                                            let lo4 = (next_u64() & 0xF) as u8;
                                            let hi4 = (next_u64() & 0xF) as u8;
                                            let bl = (next_u64() & 1) as u8;
                                            let bh = (next_u64() & 1) as u8;
                                            w |= ((lo4 | (hi4 << 4)) as u32) << (e * 8);
                                            h8 |= (bl << e) | (bh << (e + 4));
                                            let (ql, qh) = if matches!(kind, I8tcKind::Q5_0) {
                                                (
                                                    ((lo4 | (bl << 4)) as i32 - 16) as f32,
                                                    ((hi4 | (bh << 4)) as i32 - 16) as f32,
                                                )
                                            } else {
                                                ((lo4 | (bl << 4)) as f32, (hi4 | (bh << 4)) as f32)
                                            };
                                            if row < n_out {
                                                w_ref[row * n_in + k_base + t * 4 + e] = d * ql + mn;
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] = d * qh + mn;
                                            }
                                        }
                                        ref_put_u32(&mut p0, q_off, w);
                                        p0[h_off] = h8;
                                    }
                                }
                                I8tcKind::Q1_0 => {
                                    let d_off = (((kg >> 2) * n_blks + nb) * 8 + grp) * 16 + j * 2;
                                    let d = if (kg & 3) == 0 {
                                        let dv = half::f16::from_f32(((next_u64() % 9) as f32 + 1.0) * 0.0625).to_f32();
                                        ref_put_f16(&mut p1, d_off, dv);
                                        dv
                                    } else {
                                        ld_f16(&p1, d_off)
                                    };
                                    for t in 0..4 {
                                        let lane = grp * 4 + t;
                                        let mut qb = 0u8;
                                        for e in 0..4 {
                                            let bl = (next_u64() & 1) as u8;
                                            let bh = (next_u64() & 1) as u8;
                                            qb |= (bl << e) | (bh << (e + 4));
                                            if row < n_out {
                                                w_ref[row * n_in + k_base + t * 4 + e] = if bl != 0 { d } else { -d };
                                                w_ref[row * n_in + k_base + 16 + t * 4 + e] =
                                                    if bh != 0 { d } else { -d };
                                            }
                                        }
                                        p0[gid * 256 + lane * 8 + j] = qb;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        (p0, p1, p2, w_ref)
    }

    #[test]
    fn cpu_matvec_matches_reference_all_21_i8tc_kinds() {
        let all_kinds = [
            I8tcKind::Q8_0,
            I8tcKind::Q4K,
            I8tcKind::Iq3S,
            I8tcKind::Iq3Xxs,
            I8tcKind::Iq4Xs,
            I8tcKind::Iq2XxsQ4,
            I8tcKind::Iq2Q4,
            I8tcKind::Q2K,
            I8tcKind::Q3K,
            I8tcKind::Iq1S,
            I8tcKind::Iq1M,
            I8tcKind::Q2_0,
            I8tcKind::Nvfp4,
            I8tcKind::Q5_0,
            I8tcKind::Q1_0,
            I8tcKind::Q5K,
            I8tcKind::Q6K,
            I8tcKind::Q4_0,
            I8tcKind::Iq4Nl,
            I8tcKind::Mxfp4,
            I8tcKind::Q5_1,
        ];
        // Non-64-aligned `n_out = 70` tests partial trailing block masking; `n_in = 512` covers 2 superblocks.
        let (n_in, n_out) = (512usize, 70usize);
        let x0: Vec<f32> = (0..n_in).map(|i| ((i as f32 * 0.137).sin()) * 1.25).collect();
        let x1: Vec<f32> = (0..n_in).map(|i| ((i as f32 * 0.271).cos()) * 0.85).collect();

        for kind in all_kinds {
            let (p0, p1, p2, w_ref) = build_synthetic_i8tc(kind, n_in, n_out);

            // Single-row CPU matvec (AVX2/FMA on x86_64) vs f64 reference dequant dot-product.
            let mut y_got = vec![0.0f32; n_out];
            cpu_matvec_planes(kind, n_in, n_out, &p0, &p1, p2.as_deref(), &x0, &mut y_got).unwrap();

            // Multi-row batch CPU matvec vs f64 reference.
            let mut yb0 = vec![0.0f32; n_out];
            let mut yb1 = vec![0.0f32; n_out];
            let xs: [&[f32]; 2] = [&x0, &x1];
            {
                let mut ys: [&mut [f32]; 2] = [&mut yb0, &mut yb1];
                cpu_matvec_planes_batch(kind, n_in, n_out, &p0, &p1, p2.as_deref(), &xs, &mut ys).unwrap();
            }

            // Forced scalar fallback vs f64 reference.
            let mut y_scalar = vec![0.0f32; n_out];
            let n_blks = n_out.div_ceil(64);
            let out_ptr = [y_scalar.as_mut_ptr() as usize];
            compute_nb_grp_range(
                kind,
                n_in,
                n_out,
                n_blks,
                &p0,
                &p1,
                p2.as_deref(),
                &[x0.as_slice()],
                0,
                n_blks,
                false,
                &out_ptr,
            );

            for row in 0..n_out {
                let mut ref0 = 0.0f64;
                let mut ref1 = 0.0f64;
                let mut norm0 = 0.0f64;
                let mut norm1 = 0.0f64;
                for k in 0..n_in {
                    let w = w_ref[row * n_in + k] as f64;
                    let t0 = w * (x0[k] as f64);
                    let t1 = w * (x1[k] as f64);
                    ref0 += t0;
                    ref1 += t1;
                    norm0 += t0.abs();
                    norm1 += t1.abs();
                }
                let ref0 = ref0 as f32;
                let ref1 = ref1 as f32;
                // Scale near-zero dot products by a tiny fraction of the L1 norm so f32 cancellation
                // (~1e-7 * L1) doesn't masquerade as a layout error while any real bug fails loudly.
                let denom0 = ref0.abs().max((norm0 as f32) * 1e-3).max(1e-3);
                let denom1 = ref1.abs().max((norm1 as f32) * 1e-3).max(1e-3);
                let err0 = (y_got[row] - ref0).abs() / denom0;
                let err_sc = (y_scalar[row] - ref0).abs() / denom0;
                let err_b0 = (yb0[row] - ref0).abs() / denom0;
                let err_b1 = (yb1[row] - ref1).abs() / denom1;
                assert!(
                    err0 < 1e-4,
                    "{kind:?} row={row}: cpu={got} ref={ref0} norm={norm0} rel_err={err0}",
                    got = y_got[row]
                );
                assert!(err_sc < 1e-4, "{kind:?} row={row}: scalar rel_err={err_sc}");
                assert!(err_b0 < 1e-4, "{kind:?} row={row}: batch[0] rel_err={err_b0}");
                assert!(err_b1 < 1e-4, "{kind:?} row={row}: batch[1] rel_err={err_b1}");
            }
        }
    }

    #[test]
    fn cpu_swiglu_and_physical_core_detection() {
        assert!(detect_physical_cores() >= 1);
        assert!(moe_cpu_threads() >= 1);

        let mut g_neg = vec![-10.0f32, 0.0, 10.0];
        let u = vec![-10.0f32, 2.0, 10.0];
        cpu_swiglu_inplace(&mut g_neg, &u, -4.0);
        // limit=-4.0 clamps g <= 4.0 and u in [-4.0, 4.0].
        let silu = |x: f32| x / (1.0 + (-x).exp());
        assert!((g_neg[0] - silu(-10.0) * -4.0).abs() < 1e-5);
        assert!((g_neg[1] - silu(0.0) * 2.0).abs() < 1e-5);
        assert!((g_neg[2] - silu(4.0) * 4.0).abs() < 1e-5);

        let mut g_unclamped = vec![10.0f32];
        cpu_swiglu_inplace(&mut g_unclamped, &[3.0], 0.0);
        assert!((g_unclamped[0] - silu(10.0) * 3.0).abs() < 1e-4);
    }

    #[test]
    fn cpu_moe_pool_parallel_for_concurrent_ranks() {
        let pool = Arc::new(CpuMoePool::new(8));
        // Exercise 4 concurrent caller threads (simulating 4 EP ranks) across varied sizes,
        // including sizes smaller than `n_threads`, exact multiples, and larger than `n_threads`.
        let sizes = [1usize, 3, 7, 8, 9, 31, 64, 137];
        std::thread::scope(|scope| {
            for rank in 0..4usize {
                let pool = Arc::clone(&pool);
                scope.spawn(move || {
                    for iter in 0..16usize {
                        let n_items = sizes[(rank + iter) % sizes.len()];
                        let hits: Vec<AtomicUsize> = (0..n_items).map(|_| AtomicUsize::new(0)).collect();
                        pool.parallel_for(n_items, |start, end| {
                            assert!(start < end && end <= n_items, "invalid range {start}..{end} for {n_items}");
                            for slot in &hits[start..end] {
                                slot.fetch_add(1, Ordering::Relaxed);
                            }
                        });
                        for (i, slot) in hits.iter().enumerate() {
                            assert_eq!(
                                slot.load(Ordering::Relaxed),
                                1,
                                "rank={rank} iter={iter} n_items={n_items} idx={i}"
                            );
                        }
                    }
                });
            }
        });
    }
}
