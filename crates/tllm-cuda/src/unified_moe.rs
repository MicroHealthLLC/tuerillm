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

use tllm_gguf::GgmlType;

use crate::w4_marlin::{I8MoeKernels, I8tcKind, I8tcWeight, W4MarlinKernels};

/// Default per-token decay of expert use counts (LocalMaxxer `gmodel.rs`).
pub const DEFAULT_DECAY: f32 = 0.995;
/// Default multiplicative hysteresis margin for slot replacement (LocalMaxxer `gmodel.rs`).
pub const DEFAULT_HYST: f32 = 1.5;
/// Default additive hysteresis margin for slot replacement.
pub const DEFAULT_MARGIN: f32 = 0.5;
/// Default multiplicative hysteresis for non-evicting scratch admission (`use[e] > use[victim] * hyst + margin`).
pub const DEFAULT_SCRATCH_HYST: f32 = 1.0;
/// Default additive hysteresis for non-evicting scratch admission (`1.0` keeps cold one-off misses in scratch).
pub const DEFAULT_SCRATCH_MARGIN: f32 = 1.0;
/// Initial PCIe bus share of misses for [`BusShareTuner`] (starts probing 1 CPU miss on warmup layers).
pub const BUS_SHARE_INIT: f32 = 0.75;
/// Minimum PCIe bus share of misses in [`BusShareTuner`].
pub const BUS_SHARE_MIN: f32 = 0.15;
/// Maximum PCIe bus share of misses in [`BusShareTuner`] (`1.0` = pure GPU-only when PCIe beats CPU).
pub const BUS_SHARE_MAX: f32 = 1.00;
/// Fine-grained equilibrium step size after [`BUS_SHARE_FAST_OBS`] paired observations.
pub const BUS_SHARE_STEP: f32 = 0.005;
/// Fast warmup step size during the first [`BUS_SHARE_FAST_OBS`] observations per regime.
pub const BUS_SHARE_FAST_STEP: f32 = 0.05;
/// Number of initial fast-step paired CPU+PCIe observations per decode-window regime.
pub const BUS_SHARE_FAST_OBS: u32 = 24;
/// Threshold at which a lone miss (`misses == 1`) is sent to PCIe instead of CPU.
/// Kept below [`BUS_SHARE_INIT`] (`0.75`) so single-miss `B=1` steps on multi-GPU EP models
/// (where `top_k / world <= 1.5` means almost every layer has `misses <= 1`) use parallel PCIe
/// by default and only route lone misses to CPU after paired observations prove PCIe is slower.
pub const BUS_SHARE_SINGLE: f32 = 0.55;
/// Maximum batch row count belonging to small-window regime `0` (`rows <= 2` vs `rows > 2`).
pub const BUS_SMALL_MAX_ROWS: usize = 2;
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
/// Number of non-evicting off-slot VRAM scratch banks per [`TieredI8Matrix`].
pub const SCRATCH_BANKS: usize = 2;
/// Plane size threshold (`2 MiB`) above which full-duplex H2D/D2H transfers are split into
/// [`H2D_CHUNK_BYTES`] pieces (MIT-attributed: `basalt` `src/core/expert_tier_fetch.cpp:250-265`).
pub const H2D_CHUNK_THRESHOLD_BYTES: usize = 2 * 1024 * 1024;
/// Transfer piece size (`1 MiB`) used when chunking planes larger than [`H2D_CHUNK_THRESHOLD_BYTES`].
pub const H2D_CHUNK_BYTES: usize = 1024 * 1024;
/// Size of the pinned-to-device DMA transfer used by [`probe_link`] (16 MiB).
const LINK_PROBE_BYTES: usize = 16 * 1024 * 1024;
const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;
/// Minimum host `MemAvailable` headroom above buffer size before issuing `madvise(MADV_HUGEPAGE)`.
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
    /// Reusable per-step scratch buffers to avoid heap allocations in `plan_step` / `plan_step_with_share`.
    scratch_active: Vec<bool>,
    scratch_locked: Vec<bool>,
    scratch_missing: Vec<usize>,
    /// Maximum non-evicting scratch slots per wave (`0` = disabled, backwards-compatible default).
    pub scratch_cap: usize,
    /// Multiplicative hysteresis required to evict a warm permanent slot when scratch is active.
    pub scratch_hyst: f32,
    /// Additive hysteresis required to evict a warm permanent slot when scratch is active.
    pub scratch_margin: f32,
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

/// Closed-loop `cuEventQuery`-driven PCIe-vs-CPU miss split controller,
/// ported from MIT-licensed `basalt` (`include/basalt/core/tier_policy.hpp:429-507` &
/// `src/core/expert_tier_cpu.cpp:154-174`).
///
/// Tracks an independent bus share per decode-window regime (`reg = (rows > 2) as usize`):
/// - Starts probing with `BUS_SHARE_INIT` (`0.75`, ~1 CPU miss on warmup layers).
/// - After each CPU batch finishes, polls `cuEventQuery(h2d_ev)` **without blocking**:
///   - `CUDA_ERROR_NOT_READY` (PCIe still busy): shrinks `share` so CPU takes more misses.
///   - `CUDA_SUCCESS` (PCIe finished before CPU): grows `share` toward `1.0`.
/// - Once `share >= 0.995`, exits to **pure GPU-only** (zero CPU misses, zero D2H overhead),
///   strictly honoring the rule that CPU is used only when it genuinely boosts speed.
#[derive(Debug, Clone)]
pub struct BusShareTuner {
    pub enabled: bool,
    pub share: [f32; 2],
    pub obs: [u32; 2],
}

impl Default for BusShareTuner {
    fn default() -> Self {
        Self::new(moe_hybrid_enabled())
    }
}

impl BusShareTuner {
    pub fn new(enabled: bool) -> Self {
        let init = if enabled { BUS_SHARE_INIT } else { BUS_SHARE_MAX };
        Self { enabled, share: [init; 2], obs: [0; 2] }
    }

    #[inline]
    pub fn regime(rows: usize) -> usize {
        usize::from(rows > BUS_SMALL_MAX_ROWS)
    }

    /// Current bus share for `rows`'s regime (`1.0` when disabled or converged to GPU-only).
    #[inline]
    pub fn current_share(&self, rows: usize) -> f32 {
        if !self.enabled {
            BUS_SHARE_MAX
        } else {
            self.share[Self::regime(rows)]
        }
    }

    /// Decide how many of `total_misses` go to the GPU PCIe bus vs CPU fallback.
    ///
    /// Returns `(gpu_misses, should_observe)` where `should_observe` is `true` iff both
    /// GPU PCIe (`>= 1` miss) and CPU (`>= 1` miss) are running concurrently so
    /// `cuEventQuery(h2d_ev)` produces a valid closed-loop timing observation.
    pub fn split(&self, rows: usize, total_misses: usize, cpu_capable_misses: usize) -> (usize, bool) {
        if !self.enabled || total_misses == 0 || cpu_capable_misses == 0 {
            return (total_misses, false);
        }
        let s = self.share[Self::regime(rows)].clamp(BUS_SHARE_MIN, BUS_SHARE_MAX);
        if s >= 0.995 {
            return (total_misses, false);
        }
        let min_gpu = total_misses.saturating_sub(cpu_capable_misses);
        if total_misses == 1 {
            let gpu = usize::from(s >= BUS_SHARE_SINGLE).max(min_gpu);
            return (gpu, false);
        }
        let want_gpu =
            if s > 0.55 { ((total_misses as f32) * s + 0.5) as usize } else { ((total_misses as f32) * s) as usize };
        // Keep at least 1 GPU miss and 1 CPU miss while probing (`s < 0.995`) so the closed-loop
        // controller always gets a paired observation and can converge to `1.0` if PCIe wins.
        let gpu = want_gpu.clamp(1, total_misses - 1).max(min_gpu).min(total_misses);
        let cpu = total_misses - gpu;
        (gpu, gpu > 0 && cpu > 0)
    }

    /// Record one non-blocking `cuEventQuery` observation right after the CPU batch finishes:
    /// `bus_busy == true` (`CUDA_ERROR_NOT_READY`) reduces GPU share; `false` (`CUDA_SUCCESS`)
    /// increases GPU share toward pure GPU-only (`1.0`).
    pub fn observe(&mut self, rows: usize, bus_busy: bool) {
        if !self.enabled {
            return;
        }
        let reg = Self::regime(rows);
        let step = if self.obs[reg] < BUS_SHARE_FAST_OBS { BUS_SHARE_FAST_STEP } else { BUS_SHARE_STEP };
        self.obs[reg] = self.obs[reg].saturating_add(1);
        let next = self.share[reg] + if bus_busy { -step } else { step };
        self.share[reg] = next.clamp(BUS_SHARE_MIN, BUS_SHARE_MAX);
    }
}

/// Maximum tiered VRAM slot residency (`n_slots / n_local`) below which zero-config auto-hybrid
/// (`BusShareTuner`) enables CPU+GPU overlap by default.
///
/// Low-residency models (`GLM-5.3` `33%`, `Ling-3.3` `58%`, `MiniMax-M3.1` `28%`) saturate PCIe
/// and gain `+25%`..`+71%` from overlapping 32-core AVX2 CPU compute beside H2D DMA.
/// High-residency models (`DSv4.1` `82%`+) hit VRAM on almost every lookup so skipping CPU probing
/// avoids warmup latency and D2H overhead altogether.
pub const MOE_HYBRID_AUTO_MAX_RESIDENCY: f64 = 0.70;

/// Explicit hybrid mode override parsed from environment (`TLLM_MOE_HYBRID`, `TLLM_MOE_NO_CPU_FALLBACK`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeHybridPolicy {
    Auto,
    ForceOn,
    ForceOff,
}

/// Resolve explicit env overrides for hybrid CPU+GPU tiered MoE without forcing a residency choice.
pub fn moe_hybrid_policy() -> MoeHybridPolicy {
    static POLICY: OnceLock<MoeHybridPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        if std::env::var("TLLM_MOE_NO_CPU_FALLBACK").is_ok_and(|v| v == "1") {
            return MoeHybridPolicy::ForceOff;
        }
        match std::env::var("TLLM_MOE_HYBRID").as_deref() {
            Ok("0") => MoeHybridPolicy::ForceOff,
            Ok("1") => MoeHybridPolicy::ForceOn,
            _ => MoeHybridPolicy::Auto,
        }
    })
}

/// Evaluate hybrid enablement given a policy and average tiered VRAM slot residency (`n_slots / n_local`).
#[inline]
pub fn resolve_hybrid_for_residency(policy: MoeHybridPolicy, residency: f64) -> bool {
    match policy {
        MoeHybridPolicy::ForceOff => false,
        MoeHybridPolicy::ForceOn => true,
        MoeHybridPolicy::Auto => residency.is_finite() && residency < MOE_HYBRID_AUTO_MAX_RESIDENCY,
    }
}

/// Zero-config residency-aware hybrid CPU+GPU tiered MoE decision:
/// - Honors explicit `TLLM_MOE_HYBRID=0|1` and `TLLM_MOE_NO_CPU_FALLBACK=1` overrides.
/// - With zero env vars (`Auto`), enables `BusShareTuner` when average tiered slot residency
///   `n_slots / n_local < 0.70` and skips CPU probing when residency `>= 0.70`.
#[inline]
pub fn moe_hybrid_for_residency(residency: f64) -> bool {
    resolve_hybrid_for_residency(moe_hybrid_policy(), residency)
}

/// Whether compact native-bytes PCIe H2D + on-GPU repack (`native_raw`) is enabled.
/// Defaults to `true`; set `TLLM_MOE_NATIVE_H2D=0` to force pre-repacked `(p0, p1, p2)` host planes.
pub fn moe_native_h2d_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("TLLM_MOE_NATIVE_H2D").map_or(true, |v| v != "0"))
}

/// Whether closed-loop hybrid CPU+GPU tiered MoE (`BusShareTuner`) is enabled (env check only).
///
/// Backends with known tiered slot residency should prefer [`moe_hybrid_for_residency`].
pub fn moe_hybrid_enabled() -> bool {
    moe_hybrid_policy() != MoeHybridPolicy::ForceOff
}

/// Result of resolving one layer's routed experts against the slot tracker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotPlan {
    /// `(eid, slot)` permanent-slot transfers required before launching GPU compute for this wave.
    pub load: Vec<(usize, usize)>,
    /// `(eid, scratch_slot)` non-evicting cold-miss transfers staged into [`TieredScratchArena`].
    pub scratch_load: Vec<(usize, usize)>,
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
        Self {
            load: Vec::new(),
            scratch_load: Vec::new(),
            active_resident: Vec::new(),
            cpu_fallback: Vec::new(),
            deferred_wave: Vec::new(),
        }
    }

    /// True iff this wave has any GPU miss transfers (permanent or scratch).
    #[inline]
    pub fn has_gpu_misses(&self) -> bool {
        !self.load.is_empty() || !self.scratch_load.is_empty()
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
            scratch_active: vec![false; n_experts],
            scratch_locked: vec![false; n_slots],
            scratch_missing: Vec::with_capacity(n_slots.min(n_experts)),
            scratch_cap: 0,
            scratch_hyst: DEFAULT_SCRATCH_HYST,
            scratch_margin: DEFAULT_SCRATCH_MARGIN,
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

    /// Configure non-evicting scratch capacity (`top_k.min(16)`) for cold one-off misses.
    #[inline]
    pub fn set_scratch_cap(&mut self, cap: usize) {
        self.scratch_cap = cap;
    }

    /// Resolve a set of unique routed experts for the current layer execution.
    pub fn plan_step(&mut self, unique_eids: &[usize]) -> SlotPlan {
        self.plan_step_inner(unique_eids, None, None, self.scratch_cap)
    }

    /// Resolve a set of unique routed experts while capping VRAM miss admissions using
    /// stochastic rounding (`floor(share * misses) + Bernoulli(frac)`). When `policy.gpu_only`
    /// is `true`, `share` is ignored so callers without CPU execution remain safe.
    pub fn plan_step_with_share(&mut self, unique_eids: &[usize], share: f64) -> SlotPlan {
        self.plan_step_inner(unique_eids, Some(share), None, self.scratch_cap)
    }

    /// Resolve a set of unique routed experts using an explicit GPU miss budget (e.g. from
    /// [`BusShareTuner::split`]) and non-evicting `scratch_cap`.
    ///
    /// A GPU-bound miss only evicts a warm permanent slot if a free slot exists OR
    /// `use_count[e] > use_count[victim] * scratch_hyst + scratch_margin` (default `1.0x + 1.0`);
    /// otherwise it streams through `plan.scratch_load` without thrashing hot VRAM slots.
    pub fn plan_step_with_budget(
        &mut self,
        unique_eids: &[usize],
        gpu_miss_budget: Option<usize>,
        scratch_cap: usize,
    ) -> SlotPlan {
        self.plan_step_inner(unique_eids, None, gpu_miss_budget, scratch_cap)
    }

    fn plan_step_inner(
        &mut self,
        unique_eids: &[usize],
        admission_share: Option<f64>,
        explicit_gpu_budget: Option<usize>,
        scratch_cap: usize,
    ) -> SlotPlan {
        self.tick += 1;
        self.scratch_active.fill(false);
        for &e in unique_eids {
            if e < self.n_experts {
                self.scratch_active[e] = true;
                self.use_count[e] += 1.0;
                self.last_touch[e] = self.tick;
            }
        }

        let mut plan = SlotPlan::empty();

        // Pass 1: lock all currently resident hits so they cannot be evicted by a miss in this wave.
        self.scratch_missing.clear();
        for &e in unique_eids {
            if e >= self.n_experts {
                continue;
            }
            if let Some(slot) = self.exp_to_slot[e] {
                self.hits += 1;
                plan.active_resident.push((e, slot));
            } else {
                self.misses += 1;
                self.scratch_missing.push(e);
            }
        }

        // Track slots pinned by hits or loads already planned for this wave.
        self.scratch_locked.fill(false);
        for &(_, s) in &plan.active_resident {
            self.scratch_locked[s] = true;
        }

        let missing_len = self.scratch_missing.len();
        let mut admit_remaining = if let Some(budget) = explicit_gpu_budget {
            if self.policy.gpu_only {
                missing_len
            } else {
                budget.min(missing_len)
            }
        } else {
            match admission_share {
                Some(share) if !self.policy.gpu_only => admission_count(share, missing_len, &mut self.admission_rng),
                _ => missing_len,
            }
        };

        // Pass 2: assign permanent slots, non-evicting scratch slots, or CPU fallback for missing experts.
        for idx in 0..missing_len {
            let e = self.scratch_missing[idx];
            if !self.policy.gpu_only && admit_remaining == 0 {
                plan.cpu_fallback.push(e);
                continue;
            }

            if scratch_cap > 0 {
                // 2a. Free permanent slot always wins immediately.
                if let Some(free_slot) =
                    self.slot_to_exp.iter().enumerate().position(|(s, o)| !self.scratch_locked[s] && o.is_none())
                {
                    self.slot_to_exp[free_slot] = Some(e);
                    self.exp_to_slot[e] = Some(free_slot);
                    self.scratch_locked[free_slot] = true;
                    admit_remaining = admit_remaining.saturating_sub(1);
                    plan.load.push((e, free_slot));
                    continue;
                }
                // 2b. Warm permanent victim: evict ONLY when heat/hysteresis proves `e` is hotter.
                if let Some(victim_slot) = self.pick_victim_unlocked(&self.scratch_active, &self.scratch_locked, true) {
                    if let Some(old) = self.slot_to_exp[victim_slot] {
                        if self.use_count[e] > self.use_count[old] * self.scratch_hyst + self.scratch_margin {
                            self.exp_to_slot[old] = None;
                            self.evictions += 1;
                            self.slot_to_exp[victim_slot] = Some(e);
                            self.exp_to_slot[e] = Some(victim_slot);
                            self.scratch_locked[victim_slot] = true;
                            admit_remaining = admit_remaining.saturating_sub(1);
                            plan.load.push((e, victim_slot));
                            continue;
                        }
                    }
                }
                // 2c. Cold one-off miss: stream through non-evicting scratch without thrashing hot VRAM.
                if plan.scratch_load.len() < scratch_cap {
                    let s_slot = plan.scratch_load.len();
                    admit_remaining = admit_remaining.saturating_sub(1);
                    plan.scratch_load.push((e, s_slot));
                    continue;
                }
                // 2d. Scratch bank is also full: fall back to standard eviction / deferred wave / CPU.
            }

            let slot = self.pick_victim_unlocked(&self.scratch_active, &self.scratch_locked, true).or_else(|| {
                if self.policy.gpu_only {
                    self.pick_victim_unlocked(&self.scratch_active, &self.scratch_locked, false)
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
                    && explicit_gpu_budget.is_none()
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
            self.scratch_locked[slot] = true;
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
    mem_available.is_some_and(|avail| avail >= len.saturating_add(THP_HEADROOM_BYTES))
}

/// Compute 2 MiB-rounded `(reg_len, mmap_len)` for an anonymous pinned mapping.
/// Reserves one extra `HUGE_PAGE_BYTES` slack so any `base` address can be rounded up to a
/// 2 MiB boundary while keeping `[aligned_ptr, aligned_ptr + reg_len)` strictly inside
/// `[mmap_base, mmap_base + mmap_len)`.
/// MIT-attributed: `tandem.cpp` `ggml/src/ggml-cuda/ggml-cuda.cu:2220-2231`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn mmap_pin_lengths(len: usize) -> Option<(usize, usize)> {
    let reg_len = len.checked_add(HUGE_PAGE_BYTES - 1)? & !(HUGE_PAGE_BYTES - 1);
    let mmap_len = reg_len.checked_add(HUGE_PAGE_BYTES)?;
    Some((reg_len, mmap_len))
}

/// Return `true` when Linux `/proc/buddyinfo` reports at least `min_pages` ready 2 MiB-equivalent
/// hugepages (order 9 = 1 × 2 MiB, order 10 = 2 × 2 MiB, etc.) outside `DMA`/`DMA32`.
/// MIT-attributed: `basalt` `memory_advise.cpp:400-441`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn buddyinfo_has_hugepages(text: &str, min_pages: usize) -> bool {
    if min_pages == 0 {
        return true;
    }
    let mut ready_2m = 0usize;
    for line in text.lines() {
        let mut tokens = line.split_whitespace();
        if !tokens.any(|t| t == "zone") {
            continue;
        }
        let Some(zone_name) = tokens.next() else {
            continue;
        };
        if matches!(zone_name, "DMA" | "DMA32") {
            continue;
        }
        for (order, tok) in tokens.enumerate() {
            if order < 9 {
                continue;
            }
            let Ok(count) = tok.parse::<usize>() else {
                break;
            };
            let shift = u32::try_from(order - 9).ok();
            let mult = shift.and_then(|s| 1usize.checked_shl(s)).unwrap_or(usize::MAX);
            ready_2m = ready_2m.saturating_add(count.saturating_mul(mult));
            if ready_2m >= min_pages {
                return true;
            }
        }
    }
    ready_2m >= min_pages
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
    const LINUX_MADV_NOHUGEPAGE: Option<c_int> = Some(15);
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
    const LINUX_MADV_NOHUGEPAGE: Option<c_int> = None;

    /// Serialize `cuMemHostRegister_v2` calls across EP rank threads to avoid `mmap_lock` and
    /// CUDA driver registration-lock contention during parallel load.
    static REGISTER_LOCK: Mutex<()> = Mutex::new(());

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }

    /// Allocate a 2 MiB-aligned anonymous Linux mapping for buffers `>= 256 MiB`, conditionally
    /// advise `MADV_HUGEPAGE` when `MemAvailable >= reg_len + 8 GiB` and `/proc/buddyinfo` has
    /// ready order-9/10 hugepages (otherwise `MADV_NOHUGEPAGE`), and register with CUDA via
    /// `cuMemHostRegister_v2(..., PORTABLE)`.
    /// MIT-attributed: `tandem.cpp` `ggml/src/ggml-cuda/ggml-cuda.cu:2203-2258` and
    /// `basalt` `memory_advise.cpp:400-441`.
    pub(crate) fn try_alloc(len: usize) -> Option<(*mut u8, HostAllocKind)> {
        if len < MMAP_PIN_THRESHOLD_BYTES {
            return None;
        }
        let map_anon = LINUX_MAP_ANONYMOUS?;
        let (reg_len, mmap_len) = mmap_pin_lengths(len)?;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Linux anonymous mmap to avoid kcompactd pinned-RAM stalls
        let base =
            unsafe { mmap(std::ptr::null_mut(), mmap_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | map_anon, -1, 0) };
        if base == MAP_FAILED || base.is_null() {
            return None;
        }
        let base_addr = base as usize;
        let aligned_addr = (base_addr + HUGE_PAGE_BYTES - 1) & !(HUGE_PAGE_BYTES - 1);
        let aligned_ptr = aligned_addr as *mut u8;
        debug_assert!(aligned_addr - base_addr + reg_len <= mmap_len);
        debug_assert!(reg_len.is_multiple_of(HUGE_PAGE_BYTES));

        let min_hugepages = (reg_len / HUGE_PAGE_BYTES).max(1);
        let mem_avail = std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| parse_mem_available_bytes(&s));
        let has_ready_hp =
            std::fs::read_to_string("/proc/buddyinfo").ok().is_some_and(|s| buddyinfo_has_hugepages(&s, min_hugepages));
        if should_advise_hugepage(reg_len, mem_avail) && has_ready_hp {
            if let Some(madv_hp) = LINUX_MADV_HUGEPAGE {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — conditional MADV_HUGEPAGE when ready order-9/10 hugepages and headroom exist
                let _ = unsafe { madvise(aligned_ptr as *mut c_void, reg_len, madv_hp) };
            }
        } else if let Some(madv_nohp) = LINUX_MADV_NOHUGEPAGE {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — advise MADV_NOHUGEPAGE to avoid synchronous kcompactd reclaim stalls
            let _ = unsafe { madvise(aligned_ptr as *mut c_void, reg_len, madv_nohp) };
        }

        // DMA-only path (cuMemcpyHtoDAsync_v2): omit DEVICEMAP to avoid IOMMU/BAR mappings on large slabs.
        let flags = cu::CU_MEMHOSTREGISTER_PORTABLE;
        let rc = {
            let _reg_guard = REGISTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — serialize 2 MiB-aligned anon mmap registration with CUDA driver
            unsafe { cu::cuMemHostRegister_v2(aligned_ptr as *mut c_void, reg_len, flags) }
        };
        if rc != cu::CUresult::CUDA_SUCCESS {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — release anon mmap after registration failure
            unsafe {
                let _ = munmap(base, mmap_len);
            }
            return None;
        }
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

fn validate_d2h_copy_bounds(
    src_base: u64,
    src_off: usize,
    src_total_len: usize,
    len: usize,
    dst_len: usize,
) -> Result<Option<u64>> {
    if len == 0 {
        return Ok(None);
    }
    let src_end =
        src_off.checked_add(len).ok_or_else(|| anyhow::anyhow!("d2h_copy_pinned_async: src range overflow"))?;
    if src_end > src_total_len {
        bail!("d2h_copy_pinned_async: src range {src_off}..{src_end} out of bounds (len={src_total_len})");
    }
    if len > dst_len {
        bail!("d2h_copy_pinned_async: dst len {dst_len} < copy len {len}");
    }
    let src_addr = src_base
        .checked_add(src_off as u64)
        .ok_or_else(|| anyhow::anyhow!("d2h_copy_pinned_async: device ptr overflow"))?;
    Ok(Some(src_addr))
}

/// Split a plane transfer of `total_len` bytes into `(rel_off, chunk_len)` pieces.
///
/// Planes `<= H2D_CHUNK_THRESHOLD_BYTES` (`2 MiB`) stay as a single transfer to avoid
/// launching tiny calls; larger planes split into `H2D_CHUNK_BYTES` (`1 MiB`) chunks so
/// full-duplex D2H/H2D engines interleave cleanly.
/// MIT-attributed: `basalt` `src/core/expert_tier_fetch.cpp:250-265`.
pub fn h2d_chunk_ranges(total_len: usize) -> Vec<(usize, usize)> {
    if total_len == 0 {
        return Vec::new();
    }
    if total_len <= H2D_CHUNK_THRESHOLD_BYTES {
        return vec![(0, total_len)];
    }
    let mut out = Vec::with_capacity(total_len.div_ceil(H2D_CHUNK_BYTES));
    let mut off = 0usize;
    while off < total_len {
        let len = (total_len - off).min(H2D_CHUNK_BYTES);
        out.push((off, len));
        off += len;
    }
    out
}

/// Partition promotion items carrying `has_victim` flags into the 3-pass `basalt`
/// full-duplex ordering: `(pass1_d2h, pass2_independent_h2d, pass3_dependent_h2d)`.
/// MIT-attributed: `basalt` `src/core/expert_tier_fetch.cpp:250-265`.
pub fn partition_fullduplex_passes(has_victim: &[bool]) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut pass1_d2h = Vec::new();
    let mut pass2_indep_h2d = Vec::new();
    let mut pass3_dep_h2d = Vec::new();
    for (idx, &v) in has_victim.iter().enumerate() {
        if v {
            pass1_d2h.push(idx);
            pass3_dep_h2d.push(idx);
        } else {
            pass2_indep_h2d.push(idx);
        }
    }
    (pass1_d2h, pass2_indep_h2d, pass3_dep_h2d)
}

fn h2d_copy_pinned_chunked_async(
    h2d: &Arc<CudaStream>,
    src: &PinnedPlane,
    off: usize,
    len: usize,
    dst_base: u64,
    dst_off: usize,
    dst_total_len: usize,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    for (rel_off, chunk_len) in h2d_chunk_ranges(len) {
        h2d_copy_pinned_async(
            h2d,
            src,
            off.checked_add(rel_off).ok_or_else(|| anyhow::anyhow!("h2d_copy_pinned_chunked_async: src overflow"))?,
            chunk_len,
            dst_base,
            dst_off
                .checked_add(rel_off)
                .ok_or_else(|| anyhow::anyhow!("h2d_copy_pinned_chunked_async: dst overflow"))?,
            dst_total_len,
        )?;
    }
    Ok(())
}

fn d2h_copy_pinned_chunked_async(
    evict: &Arc<CudaStream>,
    src_base: u64,
    src_off: usize,
    src_total_len: usize,
    len: usize,
    dst: &mut PinnedPlane,
) -> Result<()> {
    if validate_d2h_copy_bounds(src_base, src_off, src_total_len, len, dst.len())?.is_none() {
        return Ok(());
    }
    evict.context().bind_to_thread()?;
    for (rel_off, chunk_len) in h2d_chunk_ranges(len) {
        let src_addr = src_base
            .checked_add((src_off + rel_off) as u64)
            .ok_or_else(|| anyhow::anyhow!("d2h_copy_pinned_chunked_async: device ptr overflow"))?;
        let dst_bytes = dst.slice_mut(rel_off, chunk_len);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — bounds-checked cuMemcpyDtoHAsync_v2 from VRAM slot to PinnedPlane during eviction
        let rc = unsafe {
            cu::cuMemcpyDtoHAsync_v2(dst_bytes.as_mut_ptr() as *mut c_void, src_addr, chunk_len, evict.cu_stream())
        };
        if rc != cu::CUresult::CUDA_SUCCESS {
            bail!("cuMemcpyDtoHAsync_v2 failed: {rc:?} (len={chunk_len}, src=0x{src_addr:x})");
        }
    }
    Ok(())
}

fn d2d_copy_async(stream: &Arc<CudaStream>, dst_addr: u64, src_addr: u64, len: usize) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    stream.context().bind_to_thread()?;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — bounds-checked cuMemcpyDtoDAsync_v2 promoting TieredScratchBank into TieredI8Matrix slot
    let rc = unsafe { cu::cuMemcpyDtoDAsync_v2(dst_addr, src_addr, len, stream.cu_stream()) };
    if rc != cu::CUresult::CUDA_SUCCESS {
        bail!("cuMemcpyDtoDAsync_v2 failed: {rc:?} (len={len}, dst=0x{dst_addr:x}, src=0x{src_addr:x})");
    }
    Ok(())
}

fn flush_stream_async(stream: &Arc<CudaStream>) -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — non-blocking driver submit nudge (matches basalt expert_tier_fetch.cpp:280-285)
    match unsafe { cu::cuStreamQuery(stream.cu_stream()) } {
        cu::CUresult::CUDA_SUCCESS | cu::CUresult::CUDA_ERROR_NOT_READY => Ok(()),
        other => bail!("cuStreamQuery failed: {other:?}"),
    }
}

/// Validate that a scratch bank index lies in `0..SCRATCH_BANKS`.
#[inline]
pub fn validate_scratch_bank_idx(bank_idx: usize) -> Result<usize> {
    if bank_idx >= SCRATCH_BANKS {
        bail!("TieredScratchBank: bank_idx {bank_idx} out of bounds (SCRATCH_BANKS={SCRATCH_BANKS})");
    }
    Ok(bank_idx)
}

/// Pure host-side state machine for double-buffered [`TieredScratchBank`] slots,
/// enabling CPU unit testing of lazy allocation, bounds checks, bank flips, and
/// promotion (`swap_from_scratch`) invariants without requiring a CUDA context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScratchBankState {
    allocated: [bool; SCRATCH_BANKS],
    staged_eid: [Option<usize>; SCRATCH_BANKS],
    h2d_inflight: [bool; SCRATCH_BANKS],
    d2d_inflight: [bool; SCRATCH_BANKS],
    active_bank: usize,
}

impl Default for ScratchBankState {
    fn default() -> Self {
        Self::new()
    }
}

impl ScratchBankState {
    pub const fn new() -> Self {
        Self {
            allocated: [false; SCRATCH_BANKS],
            staged_eid: [None; SCRATCH_BANKS],
            h2d_inflight: [false; SCRATCH_BANKS],
            d2d_inflight: [false; SCRATCH_BANKS],
            active_bank: 0,
        }
    }

    #[inline]
    pub fn active_bank(&self) -> usize {
        self.active_bank
    }

    /// Flip the active double-buffer bank (`0 <-> 1`) and return the new index.
    #[inline]
    pub fn flip_bank(&mut self) -> usize {
        self.active_bank ^= 1;
        self.active_bank
    }

    #[inline]
    pub fn is_allocated(&self, bank_idx: usize) -> Result<bool> {
        Ok(self.allocated[validate_scratch_bank_idx(bank_idx)?])
    }

    #[inline]
    pub fn mark_allocated(&mut self, bank_idx: usize) -> Result<()> {
        let idx = validate_scratch_bank_idx(bank_idx)?;
        self.allocated[idx] = true;
        Ok(())
    }

    #[inline]
    pub fn staged_eid(&self, bank_idx: usize) -> Result<Option<usize>> {
        Ok(self.staged_eid[validate_scratch_bank_idx(bank_idx)?])
    }

    #[inline]
    pub fn h2d_inflight(&self, bank_idx: usize) -> Result<bool> {
        Ok(self.h2d_inflight[validate_scratch_bank_idx(bank_idx)?])
    }

    #[inline]
    pub fn d2d_inflight(&self, bank_idx: usize) -> Result<bool> {
        Ok(self.d2d_inflight[validate_scratch_bank_idx(bank_idx)?])
    }

    #[inline]
    pub fn set_h2d_inflight(&mut self, bank_idx: usize, inflight: bool) -> Result<()> {
        let idx = validate_scratch_bank_idx(bank_idx)?;
        self.h2d_inflight[idx] = inflight;
        Ok(())
    }

    #[inline]
    pub fn set_d2d_inflight(&mut self, bank_idx: usize, inflight: bool) -> Result<()> {
        let idx = validate_scratch_bank_idx(bank_idx)?;
        self.d2d_inflight[idx] = inflight;
        Ok(())
    }

    #[inline]
    pub fn record_stage(&mut self, bank_idx: usize, eid: usize, h2d_inflight: bool) -> Result<()> {
        let idx = validate_scratch_bank_idx(bank_idx)?;
        self.allocated[idx] = true;
        self.staged_eid[idx] = Some(eid);
        self.h2d_inflight[idx] = h2d_inflight;
        self.d2d_inflight[idx] = false;
        Ok(())
    }

    /// Validate all invariants before promoting `eid` from `bank_idx` into `dst_slot`.
    pub fn validate_swap(&self, bank_idx: usize, eid: usize, dst_slot: usize, n_slots: usize) -> Result<()> {
        let idx = validate_scratch_bank_idx(bank_idx)?;
        if dst_slot >= n_slots {
            bail!("TieredI8Matrix::swap_from_scratch: dst_slot {dst_slot} out of bounds (n_slots={n_slots})");
        }
        if !self.allocated[idx] {
            bail!("TieredI8Matrix::swap_from_scratch: scratch bank {idx} is not allocated");
        }
        match self.staged_eid[idx] {
            Some(cur) if cur == eid => Ok(()),
            Some(cur) => {
                bail!("TieredI8Matrix::swap_from_scratch: scratch bank {idx} holds eid {cur}, expected {eid}")
            }
            None => bail!("TieredI8Matrix::swap_from_scratch: scratch bank {idx} is empty (expected eid {eid})"),
        }
    }

    #[inline]
    pub fn record_swap(&mut self, bank_idx: usize, d2d_inflight: bool) -> Result<()> {
        let idx = validate_scratch_bank_idx(bank_idx)?;
        self.h2d_inflight[idx] = false;
        self.d2d_inflight[idx] = d2d_inflight;
        Ok(())
    }

    #[inline]
    pub fn invalidate(&mut self, bank_idx: usize) -> Result<()> {
        let idx = validate_scratch_bank_idx(bank_idx)?;
        self.staged_eid[idx] = None;
        self.h2d_inflight[idx] = false;
        self.d2d_inflight[idx] = false;
        Ok(())
    }
}

/// Pure host-side state machine for shared per-GPU multi-expert double-buffered
/// [`TieredScratchArena`], testable on CPU without a CUDA context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScratchArenaState {
    cap: usize,
    active_bank: usize,
    release_pending: [bool; SCRATCH_BANKS],
    staged_count: [usize; SCRATCH_BANKS],
}

impl ScratchArenaState {
    pub const fn new(cap: usize) -> Self {
        Self { cap, active_bank: 0, release_pending: [false; SCRATCH_BANKS], staged_count: [0; SCRATCH_BANKS] }
    }

    #[inline]
    pub const fn cap(&self) -> usize {
        self.cap
    }

    #[inline]
    pub const fn active_bank(&self) -> usize {
        self.active_bank
    }

    #[inline]
    pub fn flip_bank(&mut self) -> usize {
        self.active_bank ^= 1;
        self.active_bank
    }

    #[inline]
    pub fn release_pending(&self, bank: usize) -> Result<bool> {
        Ok(self.release_pending[validate_scratch_bank_idx(bank)?])
    }

    #[inline]
    pub fn validate_slots(&self, bank: usize, loads: &[(usize, usize)]) -> Result<()> {
        let _ = validate_scratch_bank_idx(bank)?;
        for &(_eid, slot) in loads {
            if slot >= self.cap {
                bail!("TieredScratchArena: scratch_slot {slot} >= cap {}", self.cap);
            }
        }
        Ok(())
    }

    #[inline]
    pub fn mark_staged(&mut self, bank: usize, count: usize) -> Result<()> {
        let b = validate_scratch_bank_idx(bank)?;
        if count > self.cap {
            bail!("TieredScratchArena: staged count {count} > cap {}", self.cap);
        }
        self.release_pending[b] = false;
        self.staged_count[b] = count;
        Ok(())
    }

    #[inline]
    pub fn mark_released(&mut self, bank: usize, pending: bool) -> Result<()> {
        let b = validate_scratch_bank_idx(bank)?;
        self.release_pending[b] = pending;
        Ok(())
    }
}

type ScratchMatLayout = ((u64, u64, u64), (usize, usize, usize));

struct ScratchMatArena {
    _p0: CudaSlice<u8>,
    _p1: CudaSlice<u8>,
    _p2: Option<CudaSlice<u8>>,
    ptrs: (u64, u64, u64),
    lens: (usize, usize, usize),
}

/// Shared per-GPU 2-bank × `cap` (`top_k.min(16)`) non-evicting VRAM scratch arena across
/// `(gate=0, up=1, down=2)` matrices. One arena per GPU serves all tiered layers with minimal
/// VRAM footprint (~30–60 MiB) while allowing double-buffered overlap across consecutive layers.
pub struct TieredScratchArena {
    state: ScratchArenaState,
    banks: [[Option<ScratchMatArena>; 3]; SCRATCH_BANKS],
    release_events: [Option<CudaEvent>; SCRATCH_BANKS],
}

impl TieredScratchArena {
    /// Create a lazily-allocated shared scratch arena holding `cap` experts per bank (2 banks).
    pub fn new(ctx: &Arc<CudaContext>, cap: usize) -> Self {
        let ev_flags = Some(cu::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let release_events = [ctx.new_event(ev_flags).ok(), ctx.new_event(ev_flags).ok()];
        Self { state: ScratchArenaState::new(cap), banks: [[None, None, None], [None, None, None]], release_events }
    }

    #[inline]
    pub fn cap(&self) -> usize {
        self.state.cap()
    }

    #[inline]
    pub fn active_bank(&self) -> usize {
        self.state.active_bank()
    }

    #[inline]
    pub fn flip_bank(&mut self) -> usize {
        self.state.flip_bank()
    }

    /// Ensure `(bank, mat_idx)` has VRAM planes at least `(cap*b0, cap*b1, cap*b2)` bytes
    /// and return `((base0, base1, base2), (len0, len1, len2))`.
    fn ensure_mat_bank(
        &mut self,
        stream: &Arc<CudaStream>,
        bank: usize,
        mat_idx: usize,
        b0: usize,
        b1: usize,
        b2: usize,
    ) -> Result<ScratchMatLayout> {
        let b = validate_scratch_bank_idx(bank)?;
        if mat_idx >= 3 {
            bail!("TieredScratchArena: mat_idx {mat_idx} out of bounds (0..3)");
        }
        let cap = self.state.cap();
        let need0 = cap.checked_mul(b0).ok_or_else(|| anyhow::anyhow!("TieredScratchArena: cap*b0 overflow"))?;
        let need1 = cap.checked_mul(b1).ok_or_else(|| anyhow::anyhow!("TieredScratchArena: cap*b1 overflow"))?;
        let need2 = cap.checked_mul(b2).ok_or_else(|| anyhow::anyhow!("TieredScratchArena: cap*b2 overflow"))?;
        let needs_alloc = match &self.banks[b][mat_idx] {
            None => true,
            Some(cur) => cur.lens.0 < need0 || cur.lens.1 < need1 || cur.lens.2 < need2,
        };
        if needs_alloc {
            // Wave 11B fix: on mixed-quant (`UD-*`) models a later layer may grow the scratch
            // high-water mark; synchronize the bank's release event before dropping the previous
            // `CudaSlice`s so no in-flight GPU kernel can read freed memory (`CUDA_ERROR_ILLEGAL_ADDRESS`).
            if self.banks[b][mat_idx].is_some() {
                if let Some(ref ev) = self.release_events[b] {
                    if !ev.is_complete() {
                        ev.synchronize()?;
                    }
                } else {
                    stream.context().synchronize()?;
                }
            }
            let cur_lens = self.banks[b][mat_idx].as_ref().map_or((0, 0, 0), |c| c.lens);
            let alloc0 = need0.max(cur_lens.0).max(1);
            let alloc1 = need1.max(cur_lens.1).max(1);
            let alloc2 = need2.max(cur_lens.2);
            let p0 = stream.alloc_zeros::<u8>(alloc0)?;
            let p1 = stream.alloc_zeros::<u8>(alloc1)?;
            let p2 = (alloc2 > 0).then(|| stream.alloc_zeros::<u8>(alloc2)).transpose()?;
            let ptr0 = p0.device_ptr(stream).0;
            let ptr1 = p1.device_ptr(stream).0;
            let ptr2 = p2.as_ref().map_or(0, |s| s.device_ptr(stream).0);
            self.banks[b][mat_idx] = Some(ScratchMatArena {
                _p0: p0,
                _p1: p1,
                _p2: p2,
                ptrs: (ptr0, ptr1, ptr2),
                lens: (alloc0, alloc1, alloc2),
            });
        }
        let slot = self.banks[b][mat_idx].as_ref().expect("allocated");
        Ok((slot.ptrs, slot.lens))
    }

    /// Insert a GPU-only wait on `h2d` if `bank` has an in-flight kernel read from a prior layer.
    /// Does NOT clear `release_pending` here because `gate`, `up`, and `down` have distinct
    /// `h2d` streams that MUST each wait on `release_events[b]` before writing to `bank`!
    pub fn wait_release_on(&mut self, h2d: &Arc<CudaStream>, bank: usize) -> Result<()> {
        let b = validate_scratch_bank_idx(bank)?;
        if self.state.release_pending(b)? {
            if let Some(ref ev) = self.release_events[b] {
                if !ev.is_complete() {
                    h2d.wait(ev)?;
                }
            }
        }
        Ok(())
    }

    /// Record a release event on `compute` after the miss wave finishes reading `bank`, then flip banks.
    pub fn record_release_and_flip(&mut self, compute: &Arc<CudaStream>, bank: usize) -> Result<()> {
        let b = validate_scratch_bank_idx(bank)?;
        if let Some(ref ev) = self.release_events[b] {
            ev.record(compute)?;
            self.state.mark_released(b, true)?;
        } else {
            compute.synchronize()?;
            self.state.mark_released(b, false)?;
        }
        let _ = self.state.flip_bank();
        Ok(())
    }
}

/// Non-evicting single-expert VRAM staging buffer for double-buffered cold fetches on
/// [`TieredI8Matrix`] (MIT-attributed: `basalt` `src/core/expert_tier_fetch.cpp:526-588`).
///
/// Allocated lazily via [`TieredI8Matrix::ensure_scratch_bank`] so idle layers pay zero VRAM.
pub struct TieredScratchBank {
    pub p0: CudaSlice<u8>,
    pub p1: CudaSlice<u8>,
    pub p2: Option<CudaSlice<u8>>,
    ptrs: (u64, u64, u64),
    h2d_event: Option<CudaEvent>,
    release_event: Option<CudaEvent>,
}

impl TieredScratchBank {
    /// Cached device base pointers `(p0, p1, p2)` (`p2 == 0` when the matrix has no `p2` plane).
    #[inline]
    pub fn device_ptrs(&self) -> (u64, u64, u64) {
        self.ptrs
    }
}

/// Victim eviction descriptor for a slot overwrite during [`TieredI8Matrix::stage_loads_fullduplex`].
///
/// Pass 1 writes the outgoing victim's `(p0, p1, p2)` VRAM planes into `(dst_p0, dst_p1, dst_p2)`
/// on `evict_stream` and records a per-victim completion event; Pass 3 waits ONLY on that event
/// before issuing the incoming H2D overwrite.
pub struct VictimEviction<'a> {
    pub dst_p0: &'a mut PinnedPlane,
    pub dst_p1: &'a mut PinnedPlane,
    pub dst_p2: Option<&'a mut PinnedPlane>,
    /// Optional caller-owned event to record after D2H eviction completes.
    pub done_event: Option<&'a CudaEvent>,
}

/// One load request in a 3-pass full-duplex promotion batch ([`TieredI8Matrix::stage_loads_fullduplex`]).
pub struct FullDuplexLoad<'a> {
    pub eid: usize,
    pub slot: usize,
    /// When `Some`, evicts the current slot contents D2H (Pass 1) and fences only this load (Pass 3).
    /// When `None`, runs full-duplex alongside Pass 1 D2Hs (Pass 2).
    pub evict: Option<VictimEviction<'a>>,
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

/// Maximum number of compact native raw staging buffers per matrix for 2-pass batched H2D + repack.
/// Max native-raw staging buffers allocated per tiered matrix (keeps extra VRAM small while still
/// bursting multi-miss H2D DMAs ahead of `repack_i8tc_into`).
const NATIVE_RAW_BATCH_CAP: usize = 8;

/// Split `total` native loads into contiguous `(start, end)` batch ranges of at most `cap` items.
fn native_raw_batch_ranges(total: usize, cap: usize) -> Vec<(usize, usize)> {
    if total == 0 {
        return Vec::new();
    }
    let step = cap.max(1);
    let mut out = Vec::with_capacity(total.div_ceil(step));
    let mut start = 0usize;
    while start < total {
        let end = (start + step).min(total);
        out.push((start, end));
        start = end;
    }
    out
}

/// Compact native GGUF bytes held in pinned host RAM for low-quant MoE formats
/// (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`) that expand under `TLLM-INT8` repack.
/// Transferred compact over PCIe on `self.h2d` into reusable `gpu_tmps` and repacked straight
/// into the destination VRAM slot on the same stream in 2-pass batches (all DMAs, then all repacks).
struct NativeRawHost {
    host: PinnedPlane,
    ty: GgmlType,
    expert_bytes: usize,
    w4k: Arc<W4MarlinKernels>,
    gpu_tmps: Vec<CudaSlice<u8>>,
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
    native_raw: Option<NativeRawHost>,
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
    /// Second device pointer table for race-free overlap of resident GPU compute (reading
    /// `p{0,1,2}_ptrs`) with async cold-miss / scratch H2D (uploading `p{0,1,2}_ptrs_staged`).
    p0_ptrs_staged: CudaSlice<u64>,
    p1_ptrs_staged: CudaSlice<u64>,
    p2_ptrs_staged: Option<CudaSlice<u64>>,
    staged_ptrs_active: bool,
    staged_has_perm_update: bool,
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
    /// Lazily allocated double-buffered non-evicting VRAM scratch banks for cold fetches.
    scratch_banks: [Option<TieredScratchBank>; SCRATCH_BANKS],
    scratch_state: ScratchBankState,
}

impl TieredI8Matrix {
    /// Build a zero-copy tiered matrix backed by **compact native GGUF bytes** in pinned host
    /// RAM for local experts `[e_lo, e_hi)`, transferring `raw_bytes` over PCIe on `h2d` and
    /// repacking straight into the destination VRAM slot `(p0, p1, p2)` on the same stream.
    #[allow(clippy::too_many_arguments)]
    pub fn from_tiered_native_pinned_sharded(
        s: &Arc<CudaStream>,
        h2d: Arc<CudaStream>,
        w4k: Arc<W4MarlinKernels>,
        ty: GgmlType,
        n_in: usize,
        n_out: usize,
        n_experts: usize,
        e_lo: usize,
        e_hi: usize,
        n_slots: usize,
        raw_host: PinnedPlane,
    ) -> Result<Self> {
        if e_lo >= e_hi || e_hi > n_experts {
            bail!("TieredI8Matrix::from_tiered_native_pinned_sharded: bad expert range {e_lo}..{e_hi} of {n_experts}");
        }
        let (kind, b0, b1, b2) = W4MarlinKernels::i8tc_plane_bytes(ty, n_in, n_out)?;
        let raw_bytes = ty.bytes_for((n_in * n_out) as u64);
        let i8_bytes = b0 + b1 + b2;
        if raw_bytes == 0 || raw_bytes > i8_bytes {
            bail!(
                "TieredI8Matrix::from_tiered_native_pinned_sharded: raw_bytes {raw_bytes} must be in 1..={i8_bytes} for {ty:?}"
            );
        }
        let n_local = e_hi - e_lo;
        let need_raw = n_local
            .checked_mul(raw_bytes)
            .ok_or_else(|| anyhow::anyhow!("from_tiered_native_pinned_sharded: raw host size overflow"))?;
        if raw_host.len() != need_raw {
            bail!(
                "TieredI8Matrix::from_tiered_native_pinned_sharded: raw_host len {} != n_local*raw_bytes {need_raw}",
                raw_host.len()
            );
        }
        let ctx = s.context();
        let slot_p0 = s.alloc_zeros::<u8>(n_slots * b0)?;
        let slot_p1 = s.alloc_zeros::<u8>(n_slots * b1)?;
        let slot_p2 = (b2 > 0).then(|| s.alloc_zeros::<u8>(n_slots * b2)).transpose()?;
        let p0_host_tbl = vec![0u64; n_experts];
        let p1_host_tbl = vec![0u64; n_experts];
        let p2_host_tbl = (b2 > 0).then(|| vec![0u64; n_experts]);
        let p0_ptrs = s.alloc_zeros::<u64>(n_experts)?;
        let p1_ptrs = s.alloc_zeros::<u64>(n_experts)?;
        let p2_ptrs = (b2 > 0).then(|| s.alloc_zeros::<u64>(n_experts)).transpose()?;
        let p0_ptrs_staged = s.alloc_zeros::<u64>(n_experts)?;
        let p1_ptrs_staged = s.alloc_zeros::<u64>(n_experts)?;
        let p2_ptrs_staged = (b2 > 0).then(|| s.alloc_zeros::<u64>(n_experts)).transpose()?;
        let gpu_tmps = vec![h2d.alloc_zeros::<u8>(raw_bytes)?];
        let sync = TieredSyncState::new(ctx, n_experts, b2 > 0)?;
        Ok(Self {
            kind,
            n_in,
            n_out,
            n_experts,
            e_lo,
            e_hi,
            b0,
            b1,
            b2,
            host_p0: HostBacking::Pinned(PinnedPlane::zeros(0)),
            host_p1: HostBacking::Pinned(PinnedPlane::zeros(0)),
            host_p2: None,
            native_raw: Some(NativeRawHost { host: raw_host, ty, expert_bytes: raw_bytes, w4k, gpu_tmps }),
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
            p0_ptrs_staged,
            p1_ptrs_staged,
            p2_ptrs_staged,
            staged_ptrs_active: false,
            staged_has_perm_update: false,
            h2d,
            tbl_p0_pinned: sync.tbl_p0_pinned,
            tbl_p1_pinned: sync.tbl_p1_pinned,
            tbl_p2_pinned: sync.tbl_p2_pinned,
            tbl_ring_idx: 0,
            tbl_slot_used: [false; 2],
            h2d_events: sync.h2d_events,
            last_h2d_ev_idx: std::sync::atomic::AtomicUsize::new(0),
            h2d_pending: std::sync::atomic::AtomicBool::new(false),
            scratch_banks: [None, None],
            scratch_state: ScratchBankState::new(),
        })
    }

    /// True iff any backing plane streams from NVMe/SSD rather than pinned host RAM.
    #[inline]
    pub fn is_nvme(&self) -> bool {
        self.host_p0.is_nvme() || self.host_p1.is_nvme() || self.host_p2.as_ref().is_some_and(HostBacking::is_nvme)
    }

    /// Number of reusable VRAM expert slots allocated for this matrix.
    #[inline]
    pub fn n_slots(&self) -> usize {
        self.slot_p0
            .len()
            .checked_div(self.b0)
            .or_else(|| self.slot_p1.len().checked_div(self.b1))
            .or_else(|| self.slot_p2.as_ref().and_then(|p2| p2.len().checked_div(self.b2)))
            .unwrap_or(0)
    }

    /// Active scratch bank index (`0` or `1`).
    #[inline]
    pub fn active_scratch_bank(&self) -> usize {
        self.scratch_state.active_bank()
    }

    /// Flip the active double-buffer scratch bank (`0 <-> 1`) and return the new index.
    #[inline]
    pub fn flip_scratch_bank(&mut self) -> usize {
        self.scratch_state.flip_bank()
    }

    /// Device base pointers `(p0, p1, p2)` for scratch bank `bank_idx`, or `None` if `bank_idx`
    /// is out of bounds or has not been lazily allocated yet.
    #[inline]
    pub fn scratch_device_ptrs(&self, bank_idx: usize) -> Option<(u64, u64, u64)> {
        self.scratch_banks.get(bank_idx)?.as_ref().map(TieredScratchBank::device_ptrs)
    }

    /// Expert id currently staged in scratch bank `bank_idx` (if any).
    #[inline]
    pub fn scratch_staged_eid(&self, bank_idx: usize) -> Result<Option<usize>> {
        self.scratch_state.staged_eid(bank_idx)
    }

    /// Lazily allocate scratch bank `bank_idx` (`0` or `1`) with exact `(b0, b1, b2)` VRAM bytes.
    /// Zero VRAM cost until the first cold fetch calls this method.
    pub fn ensure_scratch_bank(&mut self, bank_idx: usize) -> Result<&TieredScratchBank> {
        let idx = validate_scratch_bank_idx(bank_idx)?;
        if self.scratch_banks[idx].is_none() {
            let ctx = self.h2d.context();
            let p0 = self.h2d.alloc_zeros::<u8>(self.b0)?;
            let p1 = self.h2d.alloc_zeros::<u8>(self.b1)?;
            let p2 = (self.b2 > 0).then(|| self.h2d.alloc_zeros::<u8>(self.b2)).transpose()?;
            let ptr0 = if self.b0 > 0 { p0.device_ptr(&self.h2d).0 } else { 0 };
            let ptr1 = if self.b1 > 0 { p1.device_ptr(&self.h2d).0 } else { 0 };
            let ptr2 = p2.as_ref().map_or(0, |b| b.device_ptr(&self.h2d).0);
            let h2d_event = ctx.new_event(None).ok();
            let release_event = ctx.new_event(None).ok();
            self.scratch_banks[idx] =
                Some(TieredScratchBank { p0, p1, p2, ptrs: (ptr0, ptr1, ptr2), h2d_event, release_event });
            self.scratch_state.mark_allocated(idx)?;
        }
        Ok(self.scratch_banks[idx].as_ref().expect("scratch bank allocated"))
    }

    /// Async H2D cold fetch of `eid` from pinned host planes (or NVMe staging) into non-evicting
    /// scratch bank `bank_idx` on `self.h2d`, **never evicting a warm LRU VRAM slot**.
    ///
    /// Waits on any prior `release_event` (GPU-only `cuStreamWaitEvent`) before overwriting the
    /// bank, and records `h2d_event` on `self.h2d` so callers can overlap execution and fence via
    /// [`Self::wait_scratch`] or promote via [`Self::swap_from_scratch`].
    ///
    /// MIT-attributed: `basalt` `src/core/expert_tier_fetch.cpp:526-566`.
    pub fn stage_to_scratch(&mut self, _stream: &Arc<CudaStream>, eid: usize, bank_idx: usize) -> Result<()> {
        let idx = validate_scratch_bank_idx(bank_idx)?;
        if eid >= self.n_experts {
            bail!("TieredI8Matrix::stage_to_scratch: eid {eid} out of bounds (n_experts={})", self.n_experts);
        }
        let _ = self.ensure_scratch_bank(idx)?;
        let (b0, b1, b2) = (self.b0, self.b1, self.b2);
        let bank = self.scratch_banks[idx].as_ref().expect("scratch bank allocated");
        let (dst0, dst1, dst2) = bank.ptrs;

        if self.scratch_state.d2d_inflight(idx)? {
            if let Some(ref rel_ev) = bank.release_event {
                if !rel_ev.is_complete() {
                    self.h2d.wait(rel_ev)?;
                }
            }
            self.scratch_state.set_d2d_inflight(idx, false)?;
        }
        if self.scratch_state.h2d_inflight(idx)? {
            if let Some(ref ev) = bank.h2d_event {
                if !ev.is_complete() {
                    ev.synchronize()?;
                }
            } else {
                self.h2d.synchronize()?;
            }
            self.scratch_state.set_h2d_inflight(idx, false)?;
        }

        if let Some(ref mut raw) = self.native_raw {
            let raw_off = Self::shard_plane_offset(self.e_lo, self.e_hi, eid, raw.expert_bytes)?;
            let tmp = &mut raw.gpu_tmps[0];
            let tmp_len = tmp.len();
            let (tmp_ptr, _wt) = tmp.device_ptr_mut(&self.h2d);
            h2d_copy_pinned_async(&self.h2d, &raw.host, raw_off, raw.expert_bytes, tmp_ptr, 0, tmp_len)?;
            drop(_wt);
            raw.w4k.repack_i8tc_into(
                &self.h2d,
                &raw.gpu_tmps[0],
                dst0,
                dst1,
                (b2 > 0).then_some(dst2),
                raw.ty,
                self.n_in,
                self.n_out,
            )?;
            let bank = self.scratch_banks[idx].as_ref().expect("scratch bank allocated");
            let inflight = if let Some(ref ev) = bank.h2d_event {
                ev.record(&self.h2d)?;
                let _ = flush_stream_async(&self.h2d);
                true
            } else {
                self.h2d.synchronize()?;
                false
            };
            self.scratch_state.record_stage(idx, eid, inflight)?;
            return Ok(());
        }

        let off0 = Self::shard_plane_offset(self.e_lo, self.e_hi, eid, self.b0)?;
        let off1 = Self::shard_plane_offset(self.e_lo, self.e_hi, eid, self.b1)?;
        let off2 = if self.b2 > 0 { Some(Self::shard_plane_offset(self.e_lo, self.e_hi, eid, self.b2)?) } else { None };

        // Fast path: when all present planes are NVMe-backed, read together in one io_uring batch.
        let nvme_batch_done = if let (HostBacking::Nvme(n0), HostBacking::Nvme(n1), Some(ref mut st)) =
            (&self.host_p0, &self.host_p1, self.nvme_stage.as_mut())
        {
            let has_nvme_p2 =
                matches!((&self.host_p2, off2, st.p2.as_mut()), (Some(HostBacking::Nvme(_)), Some(_), Some(_)));
            if self.host_p2.is_none() || has_nvme_p2 {
                let mut reqs: Vec<(&NvmePlane, usize, &mut [u8])> = Vec::with_capacity(3);
                if b0 > 0 {
                    reqs.push((n0, off0, st.p0.slice_mut(0, b0)));
                }
                if b1 > 0 {
                    reqs.push((n1, off1, st.p1.slice_mut(0, b1)));
                }
                if let (Some(HostBacking::Nvme(n2)), Some(o2), Some(st2)) = (&self.host_p2, off2, &mut st.p2) {
                    if b2 > 0 {
                        reqs.push((n2, o2, st2.slice_mut(0, b2)));
                    }
                }
                NvmePlane::read_batch_planes_into(&mut reqs)?;
                drop(reqs);
                if b0 > 0 {
                    h2d_copy_pinned_chunked_async(&self.h2d, &st.p0, 0, b0, dst0, 0, b0)?;
                }
                if b1 > 0 {
                    h2d_copy_pinned_chunked_async(&self.h2d, &st.p1, 0, b1, dst1, 0, b1)?;
                }
                if let (Some(st2), Some(_)) = (st.p2.as_ref(), off2) {
                    if b2 > 0 {
                        h2d_copy_pinned_chunked_async(&self.h2d, st2, 0, b2, dst2, 0, b2)?;
                    }
                }
                true
            } else {
                false
            }
        } else {
            false
        };

        if !nvme_batch_done {
            match &self.host_p0 {
                HostBacking::Pinned(p) => h2d_copy_pinned_chunked_async(&self.h2d, p, off0, b0, dst0, 0, b0)?,
                HostBacking::Nvme(n) if b0 > 0 => {
                    let st = self
                        .nvme_stage
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("TieredI8Matrix: missing NVMe stage p0"))?;
                    n.read_slice_into(off0, st.p0.slice_mut(0, b0))?;
                    h2d_copy_pinned_chunked_async(&self.h2d, &st.p0, 0, b0, dst0, 0, b0)?;
                }
                HostBacking::Nvme(_) => {}
            }
            match &self.host_p1 {
                HostBacking::Pinned(p) => h2d_copy_pinned_chunked_async(&self.h2d, p, off1, b1, dst1, 0, b1)?,
                HostBacking::Nvme(n) if b1 > 0 => {
                    let st = self
                        .nvme_stage
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("TieredI8Matrix: missing NVMe stage p1"))?;
                    n.read_slice_into(off1, st.p1.slice_mut(0, b1))?;
                    h2d_copy_pinned_chunked_async(&self.h2d, &st.p1, 0, b1, dst1, 0, b1)?;
                }
                HostBacking::Nvme(_) => {}
            }
            if let (Some(hp2), Some(o2)) = (&self.host_p2, off2) {
                match hp2 {
                    HostBacking::Pinned(p) => h2d_copy_pinned_chunked_async(&self.h2d, p, o2, b2, dst2, 0, b2)?,
                    HostBacking::Nvme(n) if b2 > 0 => {
                        let st = self
                            .nvme_stage
                            .as_mut()
                            .and_then(|s| s.p2.as_mut())
                            .ok_or_else(|| anyhow::anyhow!("TieredI8Matrix: missing NVMe stage p2"))?;
                        n.read_slice_into(o2, st.slice_mut(0, b2))?;
                        h2d_copy_pinned_chunked_async(&self.h2d, st, 0, b2, dst2, 0, b2)?;
                    }
                    HostBacking::Nvme(_) => {}
                }
            }
        }

        let bank = self.scratch_banks[idx].as_ref().expect("scratch bank allocated");
        let inflight = if let Some(ref ev) = bank.h2d_event {
            ev.record(&self.h2d)?;
            let _ = flush_stream_async(&self.h2d);
            true
        } else {
            self.h2d.synchronize()?;
            false
        };
        self.scratch_state.record_stage(idx, eid, inflight)?;
        Ok(())
    }

    /// Insert a GPU-only wait on `compute` for scratch bank `bank_idx`'s pending H2D transfer.
    pub fn wait_scratch(&self, compute: &Arc<CudaStream>, bank_idx: usize) -> Result<()> {
        let idx = validate_scratch_bank_idx(bank_idx)?;
        if !self.scratch_state.h2d_inflight(idx)? {
            return Ok(());
        }
        if let Some(ev) = self.scratch_banks[idx].as_ref().and_then(|b| b.h2d_event.as_ref()) {
            compute.wait(ev)?;
        } else {
            self.h2d.synchronize()?;
        }
        Ok(())
    }

    /// Record a release event on `stream` after a kernel finishes reading scratch bank `bank_idx`,
    /// preventing subsequent [`Self::stage_to_scratch`] calls from overwriting in-flight reads.
    pub fn record_scratch_release(&mut self, stream: &Arc<CudaStream>, bank_idx: usize) -> Result<()> {
        let idx = validate_scratch_bank_idx(bank_idx)?;
        let Some(ref bank) = self.scratch_banks[idx] else {
            return Ok(());
        };
        if let Some(ref rel_ev) = bank.release_event {
            rel_ev.record(stream)?;
            self.scratch_state.set_d2d_inflight(idx, true)?;
        } else {
            stream.synchronize()?;
            self.scratch_state.set_d2d_inflight(idx, false)?;
        }
        Ok(())
    }

    /// Promote a scratch-staged expert into permanent VRAM slot `dst_slot` via async D2D
    /// `cuMemcpyDtoDAsync_v2` instead of paying a second H2D transfer over PCIe.
    ///
    /// Also updates and uploads the device pointer tables asynchronously on `stream`, and
    /// records a release event on the scratch bank before returning.
    ///
    /// MIT-attributed: `basalt` `src/core/expert_tier_fetch.cpp:568-588`.
    pub fn swap_from_scratch(
        &mut self,
        stream: &Arc<CudaStream>,
        eid: usize,
        dst_slot: usize,
        bank_idx: usize,
    ) -> Result<()> {
        let idx = validate_scratch_bank_idx(bank_idx)?;
        let n_slots = self.n_slots();
        self.scratch_state.validate_swap(idx, eid, dst_slot, n_slots)?;
        if eid >= self.n_experts {
            bail!("TieredI8Matrix::swap_from_scratch: eid {eid} out of bounds (n_experts={})", self.n_experts);
        }
        if self.h2d_pending.load(Ordering::Acquire) {
            self.wait_loads(stream)?;
        }

        let (b0, b1, b2) = (self.b0, self.b1, self.b2);
        let dst_off0 =
            dst_slot.checked_mul(b0).ok_or_else(|| anyhow::anyhow!("swap_from_scratch: slot*b0 overflow"))?;
        let dst_off1 =
            dst_slot.checked_mul(b1).ok_or_else(|| anyhow::anyhow!("swap_from_scratch: slot*b1 overflow"))?;
        let dst_off2 =
            dst_slot.checked_mul(b2).ok_or_else(|| anyhow::anyhow!("swap_from_scratch: slot*b2 overflow"))?;

        let (src0, src1, src2) = self.scratch_banks[idx].as_ref().expect("scratch bank validated").ptrs;
        let h2d_inflight = self.scratch_state.h2d_inflight(idx)?;
        if h2d_inflight {
            if let Some(ev) = self.scratch_banks[idx].as_ref().and_then(|b| b.h2d_event.as_ref()) {
                stream.wait(ev)?;
            } else {
                self.h2d.synchronize()?;
            }
        }

        let (base0, _w0) = self.slot_p0.device_ptr_mut(stream);
        let (base1, _w1) = self.slot_p1.device_ptr_mut(stream);
        let w2_pair = self.slot_p2.as_mut().map(|p| p.device_ptr_mut(stream));
        let base2 = w2_pair.as_ref().map_or(0, |(ptr, _)| *ptr);
        let p0_addr =
            base0.checked_add(dst_off0 as u64).ok_or_else(|| anyhow::anyhow!("swap_from_scratch: p0 ptr overflow"))?;
        let p1_addr =
            base1.checked_add(dst_off1 as u64).ok_or_else(|| anyhow::anyhow!("swap_from_scratch: p1 ptr overflow"))?;
        let p2_addr =
            base2.checked_add(dst_off2 as u64).ok_or_else(|| anyhow::anyhow!("swap_from_scratch: p2 ptr overflow"))?;

        d2d_copy_async(stream, p0_addr, src0, b0)?;
        d2d_copy_async(stream, p1_addr, src1, b1)?;
        if b2 > 0 {
            if src2 == 0 || base2 == 0 {
                bail!("TieredI8Matrix::swap_from_scratch: b2={b2} missing p2 buffer");
            }
            d2d_copy_async(stream, p2_addr, src2, b2)?;
        }
        drop(w2_pair);
        drop(_w1);
        drop(_w0);

        let d2d_inflight = if let Some(rel_ev) = self.scratch_banks[idx].as_ref().and_then(|b| b.release_event.as_ref())
        {
            rel_ev.record(stream)?;
            true
        } else {
            stream.synchronize()?;
            false
        };
        self.scratch_state.record_swap(idx, d2d_inflight)?;

        // Clear any previous owner of `dst_slot` and publish `eid` on `stream`.
        for v in &mut self.p0_host_tbl {
            if *v == p0_addr {
                *v = 0;
            }
        }
        for v in &mut self.p1_host_tbl {
            if *v == p1_addr {
                *v = 0;
            }
        }
        if let Some(ref mut v2) = self.p2_host_tbl {
            for v in v2.iter_mut() {
                if *v == p2_addr {
                    *v = 0;
                }
            }
            v2[eid] = p2_addr;
        }
        self.p0_host_tbl[eid] = p0_addr;
        self.p1_host_tbl[eid] = p1_addr;
        self.upload_ptr_tables_async(stream)?;
        Ok(())
    }

    fn upload_ptr_tables_async(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        let ring_idx = self.tbl_ring_idx;
        if self.tbl_slot_used[ring_idx] {
            if let Some(ref ev) = self.h2d_events[ring_idx] {
                if !ev.is_complete() {
                    ev.synchronize()?;
                }
            } else {
                stream.synchronize()?;
            }
        }
        copy_u64_table_to_pinned(&self.p0_host_tbl, &mut self.tbl_p0_pinned[ring_idx])?;
        copy_u64_table_to_pinned(&self.p1_host_tbl, &mut self.tbl_p1_pinned[ring_idx])?;
        let ptrs_bytes0 = self.p0_ptrs.num_bytes();
        let (ptrs_base0, _wp0) = self.p0_ptrs.device_ptr_mut(stream);
        h2d_copy_pinned_async(
            stream,
            &self.tbl_p0_pinned[ring_idx],
            0,
            self.tbl_p0_pinned[ring_idx].len(),
            ptrs_base0,
            0,
            ptrs_bytes0,
        )?;
        let ptrs_bytes1 = self.p1_ptrs.num_bytes();
        let (ptrs_base1, _wp1) = self.p1_ptrs.device_ptr_mut(stream);
        h2d_copy_pinned_async(
            stream,
            &self.tbl_p1_pinned[ring_idx],
            0,
            self.tbl_p1_pinned[ring_idx].len(),
            ptrs_base1,
            0,
            ptrs_bytes1,
        )?;
        if let (Some(tbl2), Some(pinned2), Some(d2)) = (&self.p2_host_tbl, &mut self.tbl_p2_pinned, &mut self.p2_ptrs) {
            copy_u64_table_to_pinned(tbl2, &mut pinned2[ring_idx])?;
            let ptrs_bytes2 = d2.num_bytes();
            let (ptrs_base2, _wp2) = d2.device_ptr_mut(stream);
            h2d_copy_pinned_async(stream, &pinned2[ring_idx], 0, pinned2[ring_idx].len(), ptrs_base2, 0, ptrs_bytes2)?;
        }
        drop(_wp1);
        drop(_wp0);

        if let Some(ref ev) = self.h2d_events[ring_idx] {
            ev.record(stream)?;
            self.tbl_slot_used[ring_idx] = true;
            self.last_h2d_ev_idx.store(ring_idx, Ordering::Release);
            let on_h2d = std::ptr::eq(stream.cu_stream(), self.h2d.cu_stream());
            self.h2d_pending.store(on_h2d, Ordering::Release);
        } else {
            stream.synchronize()?;
            self.tbl_slot_used[ring_idx] = false;
            self.h2d_pending.store(false, Ordering::Release);
        }
        self.tbl_ring_idx = 1 - ring_idx;
        Ok(())
    }

    /// Fence `compute` on GPU (via CUDA event, no host block) for any pending H2D batch queued on
    /// `self.h2d`.
    pub fn wait_loads(&self, compute: &Arc<CudaStream>) -> Result<()> {
        if !self.h2d_pending.load(Ordering::Acquire) {
            return Ok(());
        }
        let ev_idx = self.last_h2d_ev_idx.load(Ordering::Acquire);
        if let Some(ref ev) = self.h2d_events[ev_idx] {
            compute.wait(ev)?;
        } else {
            self.h2d.synchronize()?;
        }
        self.h2d_pending.store(false, Ordering::Release);
        Ok(())
    }

    /// Non-blocking `cuEventQuery` probe: returns `true` iff the latest async H2D batch on
    /// `self.h2d` is still in flight (`CUDA_ERROR_NOT_READY`). Never synchronizes.
    pub fn h2d_is_busy(&self) -> bool {
        if !self.h2d_pending.load(Ordering::Acquire) {
            return false;
        }
        let ev_idx = self.last_h2d_ev_idx.load(Ordering::Acquire);
        self.h2d_events[ev_idx].as_ref().is_some_and(|ev| !ev.is_complete())
    }

    /// Select whether kernel launches read the committed permanent pointer table (`false`)
    /// or the staged miss-wave pointer table (`true`).
    #[inline]
    pub fn set_staged_ptrs_active(&mut self, active: bool) {
        self.staged_ptrs_active = active;
    }

    /// Stage both permanent `perm_loads` and non-evicting `scratch_loads` asynchronously onto
    /// `self.h2d` and upload the combined pointer table into `p{0,1,2}_ptrs_staged` (leaving
    /// `p{0,1,2}_ptrs` untouched so the caller can launch the resident GPU wave concurrently on
    /// `compute` with zero data race!).
    pub fn stage_step_to_staged_async(
        &mut self,
        perm_loads: &[(usize, usize)],
        scratch_loads: &[(usize, usize)],
        arena: Option<&mut TieredScratchArena>,
        bank: usize,
        mat_idx: usize,
    ) -> Result<bool> {
        let has_perm = perm_loads.iter().any(|&(eid, _)| eid < self.n_experts);
        let has_scratch = scratch_loads.iter().any(|&(eid, _)| eid < self.n_experts);
        if !has_perm && !has_scratch {
            self.staged_has_perm_update = false;
            return Ok(false);
        }
        let ring_idx = self.tbl_ring_idx;
        if self.tbl_slot_used[ring_idx] {
            if let Some(ref ev) = self.h2d_events[ring_idx] {
                if !ev.is_complete() {
                    ev.synchronize()?;
                }
            } else {
                self.h2d.synchronize()?;
            }
        }
        let (n_experts, e_lo, e_hi, b0, b1, b2) = (self.n_experts, self.e_lo, self.e_hi, self.b0, self.b1, self.b2);
        let dst_len0 = self.slot_p0.len();
        let dst_len1 = self.slot_p1.len();
        let dst_len2 = self.slot_p2.as_ref().map_or(0, CudaSlice::len);
        let (base0, _w0) = self.slot_p0.device_ptr_mut(&self.h2d);
        let (base1, _w1) = self.slot_p1.device_ptr_mut(&self.h2d);
        let w2_pair = self.slot_p2.as_mut().map(|p| p.device_ptr_mut(&self.h2d));
        let base2 = w2_pair.as_ref().map_or(0, |(ptr, _)| *ptr);

        let scratch_ptrs_lens = if has_scratch {
            let ar = arena.ok_or_else(|| {
                anyhow::anyhow!("stage_step_to_staged_async: scratch_loads requires TieredScratchArena")
            })?;
            ar.state.validate_slots(bank, scratch_loads)?;
            ar.wait_release_on(&self.h2d, bank)?;
            Some(ar.ensure_mat_bank(&self.h2d, bank, mat_idx, b0, b1, b2)?)
        } else {
            None
        };

        // Track scratch pointer overrides separately so `self.p{0,1,2}_host_tbl` remains strictly permanent-only.
        let mut scratch_overrides: Vec<(usize, u64, u64, u64)> = Vec::with_capacity(scratch_loads.len());
        let mut stage_dirty = false;

        if let Some(ref mut raw) = self.native_raw {
            let mut pending: Vec<(usize, u64, u64, u64)> = Vec::with_capacity(perm_loads.len() + scratch_loads.len());
            for &(eid, slot) in perm_loads {
                if eid >= n_experts {
                    continue;
                }
                let p0_addr = base0 + (slot * b0) as u64;
                let p1_addr = base1 + (slot * b1) as u64;
                let p2_addr = base2 + (slot * b2) as u64;
                let raw_off = Self::shard_plane_offset(e_lo, e_hi, eid, raw.expert_bytes)?;
                for v in &mut self.p0_host_tbl {
                    if *v == p0_addr {
                        *v = 0;
                    }
                }
                for v in &mut self.p1_host_tbl {
                    if *v == p1_addr {
                        *v = 0;
                    }
                }
                if let Some(ref mut v2) = self.p2_host_tbl {
                    for v in v2.iter_mut() {
                        if *v == p2_addr {
                            *v = 0;
                        }
                    }
                    v2[eid] = p2_addr;
                }
                self.p0_host_tbl[eid] = p0_addr;
                self.p1_host_tbl[eid] = p1_addr;
                pending.push((raw_off, p0_addr, p1_addr, p2_addr));
            }
            if let Some(((s_base0, s_base1, s_base2), _)) = scratch_ptrs_lens {
                for &(eid, s_slot) in scratch_loads {
                    if eid >= n_experts {
                        continue;
                    }
                    let p0_addr = s_base0 + (s_slot * b0) as u64;
                    let p1_addr = s_base1 + (s_slot * b1) as u64;
                    let p2_addr = if b2 > 0 { s_base2 + (s_slot * b2) as u64 } else { 0 };
                    let raw_off = Self::shard_plane_offset(e_lo, e_hi, eid, raw.expert_bytes)?;
                    scratch_overrides.push((eid, p0_addr, p1_addr, p2_addr));
                    pending.push((raw_off, p0_addr, p1_addr, p2_addr));
                }
            }
            if !pending.is_empty() {
                let want_tmps = pending.len().min(NATIVE_RAW_BATCH_CAP);
                while raw.gpu_tmps.len() < want_tmps {
                    // Require >= 6 GiB free VRAM before lazily growing per-matrix staging buffers:
                    // models with large recurrent states (e.g. GLM-5.3 KDA: 4.66 GiB at B=32) hold
                    // that free headroom for concurrent sequence states allocated later at B=32.
                    let free_ok = cudarc::driver::result::mem_get_info()
                        .map(|(free, _)| free >= raw.expert_bytes.saturating_mul(2).saturating_add(6usize << 30))
                        .unwrap_or(false);
                    if !free_ok {
                        break;
                    }
                    let Ok(buf) = self.h2d.alloc_zeros::<u8>(raw.expert_bytes) else {
                        break;
                    };
                    raw.gpu_tmps.push(buf);
                }
                let batch_cap = raw.gpu_tmps.len().max(1);
                for (start, end) in native_raw_batch_ranges(pending.len(), batch_cap) {
                    let chunk = &pending[start..end];
                    for (bi, &(raw_off, _, _, _)) in chunk.iter().enumerate() {
                        let tmp = &mut raw.gpu_tmps[bi];
                        let tmp_len = tmp.len();
                        let (tmp_ptr, _wt) = tmp.device_ptr_mut(&self.h2d);
                        h2d_copy_pinned_async(&self.h2d, &raw.host, raw_off, raw.expert_bytes, tmp_ptr, 0, tmp_len)?;
                        drop(_wt);
                    }
                    for (bi, &(_, p0_addr, p1_addr, p2_addr)) in chunk.iter().enumerate() {
                        raw.w4k.repack_i8tc_into(
                            &self.h2d,
                            &raw.gpu_tmps[bi],
                            p0_addr,
                            p1_addr,
                            (b2 > 0).then_some(p2_addr),
                            raw.ty,
                            self.n_in,
                            self.n_out,
                        )?;
                    }
                }
            }
        } else {
            for &(eid, slot) in perm_loads {
                if eid >= n_experts {
                    continue;
                }
                let dst_off0 = slot * b0;
                let dst_off1 = slot * b1;
                let dst_off2 = slot * b2;
                let p0_addr = base0 + dst_off0 as u64;
                let p1_addr = base1 + dst_off1 as u64;
                let p2_addr = base2 + dst_off2 as u64;
                for v in &mut self.p0_host_tbl {
                    if *v == p0_addr {
                        *v = 0;
                    }
                }
                for v in &mut self.p1_host_tbl {
                    if *v == p1_addr {
                        *v = 0;
                    }
                }
                if let Some(ref mut v2) = self.p2_host_tbl {
                    for v in v2.iter_mut() {
                        if *v == p2_addr {
                            *v = 0;
                        }
                    }
                    v2[eid] = p2_addr;
                }
                let off0 = Self::shard_plane_offset(e_lo, e_hi, eid, b0)?;
                let off1 = Self::shard_plane_offset(e_lo, e_hi, eid, b1)?;
                let off2 = if b2 > 0 { Some(Self::shard_plane_offset(e_lo, e_hi, eid, b2)?) } else { None };
                if stage_dirty {
                    self.h2d.synchronize()?;
                }
                let u0 = stage_plane_async(
                    &self.h2d,
                    &self.host_p0,
                    self.nvme_stage.as_mut().map(|st| &mut st.p0),
                    off0,
                    b0,
                    base0,
                    dst_off0,
                    dst_len0,
                )?;
                let u1 = stage_plane_async(
                    &self.h2d,
                    &self.host_p1,
                    self.nvme_stage.as_mut().map(|st| &mut st.p1),
                    off1,
                    b1,
                    base1,
                    dst_off1,
                    dst_len1,
                )?;
                let mut u2 = false;
                if let (Some(hp2), Some(o2)) = (&self.host_p2, off2) {
                    u2 = stage_plane_async(
                        &self.h2d,
                        hp2,
                        self.nvme_stage.as_mut().and_then(|st| st.p2.as_mut()),
                        o2,
                        b2,
                        base2,
                        dst_off2,
                        dst_len2,
                    )?;
                }
                stage_dirty = u0 || u1 || u2;
                self.p0_host_tbl[eid] = p0_addr;
                self.p1_host_tbl[eid] = p1_addr;
            }
            if let Some(((s_base0, s_base1, s_base2), (s_len0, s_len1, s_len2))) = scratch_ptrs_lens {
                for &(eid, s_slot) in scratch_loads {
                    if eid >= n_experts {
                        continue;
                    }
                    let dst_off0 = s_slot * b0;
                    let dst_off1 = s_slot * b1;
                    let dst_off2 = s_slot * b2;
                    let p0_addr = s_base0 + dst_off0 as u64;
                    let p1_addr = s_base1 + dst_off1 as u64;
                    let p2_addr = if b2 > 0 { s_base2 + dst_off2 as u64 } else { 0 };
                    let off0 = Self::shard_plane_offset(e_lo, e_hi, eid, b0)?;
                    let off1 = Self::shard_plane_offset(e_lo, e_hi, eid, b1)?;
                    let off2 = if b2 > 0 { Some(Self::shard_plane_offset(e_lo, e_hi, eid, b2)?) } else { None };
                    if stage_dirty {
                        self.h2d.synchronize()?;
                    }
                    let u0 = stage_plane_async(
                        &self.h2d,
                        &self.host_p0,
                        self.nvme_stage.as_mut().map(|st| &mut st.p0),
                        off0,
                        b0,
                        s_base0,
                        dst_off0,
                        s_len0,
                    )?;
                    let u1 = stage_plane_async(
                        &self.h2d,
                        &self.host_p1,
                        self.nvme_stage.as_mut().map(|st| &mut st.p1),
                        off1,
                        b1,
                        s_base1,
                        dst_off1,
                        s_len1,
                    )?;
                    let mut u2 = false;
                    if let (Some(hp2), Some(o2)) = (&self.host_p2, off2) {
                        u2 = stage_plane_async(
                            &self.h2d,
                            hp2,
                            self.nvme_stage.as_mut().and_then(|st| st.p2.as_mut()),
                            o2,
                            b2,
                            s_base2,
                            dst_off2,
                            s_len2,
                        )?;
                    }
                    stage_dirty = u0 || u1 || u2;
                    scratch_overrides.push((eid, p0_addr, p1_addr, p2_addr));
                }
            }
        }
        drop(w2_pair);
        drop(_w1);
        drop(_w0);

        // Build staged pointer table in pinned mirror (permanent + temporary scratch overrides)
        // and DMA to `p{0,1,2}_ptrs_staged` so `p{0,1,2}_ptrs` stays race-free for resident wave.
        copy_u64_table_to_pinned(&self.p0_host_tbl, &mut self.tbl_p0_pinned[ring_idx])?;
        copy_u64_table_to_pinned(&self.p1_host_tbl, &mut self.tbl_p1_pinned[ring_idx])?;
        for &(eid, p0a, p1a, _) in &scratch_overrides {
            self.tbl_p0_pinned[ring_idx].slice_mut(eid * 8, 8).copy_from_slice(&p0a.to_ne_bytes());
            self.tbl_p1_pinned[ring_idx].slice_mut(eid * 8, 8).copy_from_slice(&p1a.to_ne_bytes());
        }
        let ptrs_bytes0 = self.p0_ptrs_staged.num_bytes();
        let (ptrs_base0, _wp0) = self.p0_ptrs_staged.device_ptr_mut(&self.h2d);
        h2d_copy_pinned_async(
            &self.h2d,
            &self.tbl_p0_pinned[ring_idx],
            0,
            self.tbl_p0_pinned[ring_idx].len(),
            ptrs_base0,
            0,
            ptrs_bytes0,
        )?;
        let ptrs_bytes1 = self.p1_ptrs_staged.num_bytes();
        let (ptrs_base1, _wp1) = self.p1_ptrs_staged.device_ptr_mut(&self.h2d);
        h2d_copy_pinned_async(
            &self.h2d,
            &self.tbl_p1_pinned[ring_idx],
            0,
            self.tbl_p1_pinned[ring_idx].len(),
            ptrs_base1,
            0,
            ptrs_bytes1,
        )?;
        if let (Some(tbl2), Some(pinned2), Some(d2)) =
            (&self.p2_host_tbl, &mut self.tbl_p2_pinned, &mut self.p2_ptrs_staged)
        {
            copy_u64_table_to_pinned(tbl2, &mut pinned2[ring_idx])?;
            for &(eid, _, _, p2a) in &scratch_overrides {
                pinned2[ring_idx].slice_mut(eid * 8, 8).copy_from_slice(&p2a.to_ne_bytes());
            }
            let ptrs_bytes2 = d2.num_bytes();
            let (ptrs_base2, _wp2) = d2.device_ptr_mut(&self.h2d);
            h2d_copy_pinned_async(
                &self.h2d,
                &pinned2[ring_idx],
                0,
                pinned2[ring_idx].len(),
                ptrs_base2,
                0,
                ptrs_bytes2,
            )?;
        }
        drop(_wp1);
        drop(_wp0);

        if let Some(ref ev) = self.h2d_events[ring_idx] {
            ev.record(&self.h2d)?;
            let _ = flush_stream_async(&self.h2d);
            self.tbl_slot_used[ring_idx] = true;
            self.last_h2d_ev_idx.store(ring_idx, Ordering::Release);
            self.h2d_pending.store(true, Ordering::Release);
        } else {
            self.h2d.synchronize()?;
            self.tbl_slot_used[ring_idx] = false;
            self.h2d_pending.store(false, Ordering::Release);
        }
        self.tbl_ring_idx = 1 - ring_idx;
        self.staged_has_perm_update = has_perm;
        Ok(true)
    }

    /// Finalize a miss wave that read `p{0,1,2}_ptrs_staged`, restoring `p{0,1,2}_ptrs` to the
    /// exact clean permanent-only pointer table with zero DMA when either `perm` or `scratch` was empty.
    pub fn finish_miss_wave(&mut self, compute: &Arc<CudaStream>, had_scratch: bool) -> Result<()> {
        self.staged_ptrs_active = false;
        let had_perm = self.staged_has_perm_update;
        self.staged_has_perm_update = false;
        if had_perm && !had_scratch {
            // `p{0,1,2}_ptrs_staged` holds the exact clean updated permanent table -> O(1) swap!
            std::mem::swap(&mut self.p0_ptrs, &mut self.p0_ptrs_staged);
            std::mem::swap(&mut self.p1_ptrs, &mut self.p1_ptrs_staged);
            std::mem::swap(&mut self.p2_ptrs, &mut self.p2_ptrs_staged);
        } else if had_perm && had_scratch {
            // Both permanent updates and temporary scratch pointers were in `_staged`:
            // upload clean permanent-only `p{0,1,2}_host_tbl` (~2 KiB) into `p{0,1,2}_ptrs` on `compute`.
            self.upload_ptr_tables_async(compute)?;
        }
        // When `!had_perm`, `p{0,1,2}_ptrs` is already clean permanent-only -> zero work!
        Ok(())
    }

    /// 3-pass full-duplex promotion pipelining across `evict_stream` (D2H) and `self.h2d` (H2D).
    ///
    /// - **Pass 1**: queues all victim D2H evictions on `evict_stream` (or `self.h2d` if `None`)
    ///   and records one per-victim completion `CUevent`.
    /// - **Pass 2**: queues all independent H2Ds (`evict: None`) on `self.h2d` full-duplex beside
    ///   Pass 1 D2Hs.
    /// - **Pass 3**: waits ONLY on each victim's own D2H event (not the whole batch), then queues
    ///   its replacement H2D into the vacated slot.
    ///
    /// Planes larger than [`H2D_CHUNK_THRESHOLD_BYTES`] (`2 MiB`) are split into
    /// [`H2D_CHUNK_BYTES`] (`1 MiB`) chunks so D2H and H2D engines interleave cleanly.
    ///
    /// MIT-attributed: `basalt` `src/core/expert_tier_fetch.cpp:250-265`.
    pub fn stage_loads_fullduplex(
        &mut self,
        compute: &Arc<CudaStream>,
        evict_stream: Option<&Arc<CudaStream>>,
        loads: &mut [FullDuplexLoad<'_>],
    ) -> Result<bool> {
        if self.native_raw.is_some() {
            bail!("TieredI8Matrix::stage_loads_fullduplex: unsupported for native-raw host backing");
        }
        let _ = compute;
        if loads.is_empty() || !loads.iter().any(|l| l.eid < self.n_experts) {
            return Ok(false);
        }
        let (n_experts, e_lo, e_hi, b0, b1, b2) = (self.n_experts, self.e_lo, self.e_hi, self.b0, self.b1, self.b2);
        let n_slots = self.n_slots();

        // Pre-validate bounds before issuing any GPU DMA.
        let mut has_victim = Vec::with_capacity(loads.len());
        for l in loads.iter() {
            if l.eid >= n_experts {
                has_victim.push(false);
                continue;
            }
            if l.slot >= n_slots {
                bail!("stage_loads_fullduplex: slot {} out of bounds (n_slots={n_slots})", l.slot);
            }
            let _ = Self::shard_plane_offset(e_lo, e_hi, l.eid, b0)?;
            let _ = Self::shard_plane_offset(e_lo, e_hi, l.eid, b1)?;
            if b2 > 0 {
                let _ = Self::shard_plane_offset(e_lo, e_hi, l.eid, b2)?;
            }
            if let Some(ref ev) = l.evict {
                if ev.dst_p0.len() < b0 {
                    bail!("stage_loads_fullduplex: victim dst_p0 len {} < b0 {b0}", ev.dst_p0.len());
                }
                if ev.dst_p1.len() < b1 {
                    bail!("stage_loads_fullduplex: victim dst_p1 len {} < b1 {b1}", ev.dst_p1.len());
                }
                if b2 > 0 {
                    let dst2 = ev
                        .dst_p2
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("stage_loads_fullduplex: b2={b2} requires victim dst_p2"))?;
                    if dst2.len() < b2 {
                        bail!("stage_loads_fullduplex: victim dst_p2 len {} < b2 {b2}", dst2.len());
                    }
                }
                has_victim.push(true);
            } else {
                has_victim.push(false);
            }
        }
        let (pass1_d2h, pass2_indep_h2d, pass3_dep_h2d) = partition_fullduplex_passes(&has_victim);

        let dst_len0 = self.slot_p0.len();
        let dst_len1 = self.slot_p1.len();
        let dst_len2 = self.slot_p2.as_ref().map_or(0, CudaSlice::len);
        let (base0, _w0) = self.slot_p0.device_ptr_mut(&self.h2d);
        let (base1, _w1) = self.slot_p1.device_ptr_mut(&self.h2d);
        let w2_pair = self.slot_p2.as_mut().map(|p| p.device_ptr_mut(&self.h2d));
        let base2 = w2_pair.as_ref().map_or(0, |(ptr, _)| *ptr);

        // Pass 1: queue all victim D2H evictions on `evict_stream` (or `self.h2d` if absent).
        let d2h_stream = evict_stream.unwrap_or(&self.h2d);
        let separate_evict = evict_stream.is_some();
        let mut owned_evict_events: Vec<Option<CudaEvent>> = (0..loads.len()).map(|_| None).collect();
        if !pass1_d2h.is_empty() {
            let ctx = d2h_stream.context();
            for &idx in &pass1_d2h {
                let slot = loads[idx].slot;
                let src_off0 = slot.checked_mul(b0).ok_or_else(|| anyhow::anyhow!("fullduplex: slot*b0 overflow"))?;
                let src_off1 = slot.checked_mul(b1).ok_or_else(|| anyhow::anyhow!("fullduplex: slot*b1 overflow"))?;
                let src_off2 = slot.checked_mul(b2).ok_or_else(|| anyhow::anyhow!("fullduplex: slot*b2 overflow"))?;
                let ev = loads[idx].evict.as_mut().expect("pass1 item has victim eviction");
                d2h_copy_pinned_chunked_async(d2h_stream, base0, src_off0, dst_len0, b0, ev.dst_p0)?;
                d2h_copy_pinned_chunked_async(d2h_stream, base1, src_off1, dst_len1, b1, ev.dst_p1)?;
                if let (Some(dst2), true) = (ev.dst_p2.as_mut(), b2 > 0) {
                    d2h_copy_pinned_chunked_async(d2h_stream, base2, src_off2, dst_len2, b2, dst2)?;
                }
                if separate_evict {
                    if let Some(user_ev) = ev.done_event {
                        user_ev.record(d2h_stream)?;
                    } else if let Ok(tmp_ev) = ctx.new_event(None) {
                        tmp_ev.record(d2h_stream)?;
                        owned_evict_events[idx] = Some(tmp_ev);
                    }
                }
            }
            if separate_evict {
                flush_stream_async(d2h_stream)?;
            }
        }

        // Helper closure to queue one item's chunked H2D and update host pointer tables.
        let mut stage_dirty = false;
        let mut queued = false;
        let mut queue_one_h2d = |eid: usize, slot: usize| -> Result<()> {
            let off0 = Self::shard_plane_offset(e_lo, e_hi, eid, b0)?;
            let off1 = Self::shard_plane_offset(e_lo, e_hi, eid, b1)?;
            let off2 = if b2 > 0 { Some(Self::shard_plane_offset(e_lo, e_hi, eid, b2)?) } else { None };
            let dst_off0 = slot.checked_mul(b0).ok_or_else(|| anyhow::anyhow!("fullduplex: slot*b0 overflow"))?;
            let dst_off1 = slot.checked_mul(b1).ok_or_else(|| anyhow::anyhow!("fullduplex: slot*b1 overflow"))?;
            let dst_off2 = slot.checked_mul(b2).ok_or_else(|| anyhow::anyhow!("fullduplex: slot*b2 overflow"))?;
            let p0_addr =
                base0.checked_add(dst_off0 as u64).ok_or_else(|| anyhow::anyhow!("fullduplex: p0 overflow"))?;
            let p1_addr =
                base1.checked_add(dst_off1 as u64).ok_or_else(|| anyhow::anyhow!("fullduplex: p1 overflow"))?;
            let p2_addr =
                base2.checked_add(dst_off2 as u64).ok_or_else(|| anyhow::anyhow!("fullduplex: p2 overflow"))?;
            for v in &mut self.p0_host_tbl {
                if *v == p0_addr {
                    *v = 0;
                }
            }
            for v in &mut self.p1_host_tbl {
                if *v == p1_addr {
                    *v = 0;
                }
            }
            if let Some(ref mut v2) = self.p2_host_tbl {
                for v in v2.iter_mut() {
                    if *v == p2_addr {
                        *v = 0;
                    }
                }
            }
            if stage_dirty {
                self.h2d.synchronize()?;
            }
            let used0 = match &self.host_p0 {
                HostBacking::Pinned(p) => {
                    h2d_copy_pinned_chunked_async(&self.h2d, p, off0, b0, base0, dst_off0, dst_len0)?;
                    false
                }
                HostBacking::Nvme(n) if b0 > 0 => {
                    let st = self
                        .nvme_stage
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("TieredI8Matrix: missing NVMe stage p0"))?;
                    n.read_slice_into(off0, st.p0.slice_mut(0, b0))?;
                    h2d_copy_pinned_chunked_async(&self.h2d, &st.p0, 0, b0, base0, dst_off0, dst_len0)?;
                    true
                }
                HostBacking::Nvme(_) => false,
            };
            let used1 = match &self.host_p1 {
                HostBacking::Pinned(p) => {
                    h2d_copy_pinned_chunked_async(&self.h2d, p, off1, b1, base1, dst_off1, dst_len1)?;
                    false
                }
                HostBacking::Nvme(n) if b1 > 0 => {
                    let st = self
                        .nvme_stage
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("TieredI8Matrix: missing NVMe stage p1"))?;
                    n.read_slice_into(off1, st.p1.slice_mut(0, b1))?;
                    h2d_copy_pinned_chunked_async(&self.h2d, &st.p1, 0, b1, base1, dst_off1, dst_len1)?;
                    true
                }
                HostBacking::Nvme(_) => false,
            };
            let mut used2 = false;
            if let (Some(hp2), Some(tbl2), Some(o2)) = (&self.host_p2, &mut self.p2_host_tbl, off2) {
                used2 = match hp2 {
                    HostBacking::Pinned(p) => {
                        h2d_copy_pinned_chunked_async(&self.h2d, p, o2, b2, base2, dst_off2, dst_len2)?;
                        false
                    }
                    HostBacking::Nvme(n) if b2 > 0 => {
                        let st = self
                            .nvme_stage
                            .as_mut()
                            .and_then(|s| s.p2.as_mut())
                            .ok_or_else(|| anyhow::anyhow!("TieredI8Matrix: missing NVMe stage p2"))?;
                        n.read_slice_into(o2, st.slice_mut(0, b2))?;
                        h2d_copy_pinned_chunked_async(&self.h2d, st, 0, b2, base2, dst_off2, dst_len2)?;
                        true
                    }
                    HostBacking::Nvme(_) => false,
                };
                tbl2[eid] = p2_addr;
            }
            stage_dirty = used0 || used1 || used2;
            self.p0_host_tbl[eid] = p0_addr;
            self.p1_host_tbl[eid] = p1_addr;
            queued = true;
            Ok(())
        };

        // Pass 2: submit independent H2Ds full-duplex beside Pass 1 D2Hs.
        for &idx in &pass2_indep_h2d {
            let eid = loads[idx].eid;
            if eid >= n_experts {
                continue;
            }
            let slot = loads[idx].slot;
            queue_one_h2d(eid, slot)?;
        }

        // Pass 3: submit victim-replacing H2Ds waiting ONLY on their victim's D2H event.
        for &idx in &pass3_dep_h2d {
            let eid = loads[idx].eid;
            let slot = loads[idx].slot;
            if separate_evict {
                let user_ev = loads[idx].evict.as_ref().and_then(|ev| ev.done_event);
                if let Some(ev) = user_ev.or(owned_evict_events[idx].as_ref()) {
                    self.h2d.wait(ev)?;
                } else {
                    d2h_stream.synchronize()?;
                }
            }
            queue_one_h2d(eid, slot)?;
        }

        drop(queue_one_h2d);
        drop(w2_pair);
        drop(_w1);
        drop(_w0);

        if !queued {
            return Ok(false);
        }
        let h2d_stream = Arc::clone(&self.h2d);
        self.upload_ptr_tables_async(&h2d_stream)?;
        flush_stream_async(&self.h2d)?;
        Ok(true)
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

    /// Actual host-to-device PCIe transfer size in bytes for a single expert.
    /// Smaller than [`Self::expert_bytes`] when backed by compact native GGUF bytes
    /// that are repacked on GPU after H2D.
    #[inline]
    pub fn host_transfer_bytes(&self) -> usize {
        self.native_raw.as_ref().map_or(self.b0 + self.b1 + self.b2, |r| r.expert_bytes)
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

    /// True iff this matrix stores compact native GGUF bytes in pinned host RAM.
    #[inline]
    pub fn is_native_raw(&self) -> bool {
        self.native_raw.is_some()
    }

    /// Read-only view of one expert's compact native GGUF bytes `(GgmlType, &[u8])` in pinned
    /// host RAM when backed by `native_raw` (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
    /// `Q2_K`, `Q4_K`) and `eid` lies in `[e_lo, e_hi)`.
    #[inline]
    pub fn host_native_expert(&self, eid: usize) -> Option<(GgmlType, &[u8])> {
        let raw = self.native_raw.as_ref()?;
        if eid < self.e_lo || eid >= self.e_hi {
            return None;
        }
        let off = (eid - self.e_lo).checked_mul(raw.expert_bytes)?;
        Some((raw.ty, raw.host.slice(off, raw.expert_bytes)))
    }

    /// Read-only view of one expert's canonical `(p0, p1, p2)` bytes in pinned host RAM.
    ///
    /// Returns `None` when any plane is NVMe-backed (`HostBacking::Nvme`) or when `eid` lies
    /// outside this matrix's local shard range `[e_lo, e_hi)`, so callers cleanly route those
    /// experts over GPU / `io_uring`.
    #[inline]
    #[allow(clippy::type_complexity)]
    pub fn host_expert_planes(&self, eid: usize) -> Option<(&[u8], &[u8], Option<&[u8]>)> {
        if self.native_raw.is_some() || eid < self.e_lo || eid >= self.e_hi {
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

/// Opt-in CPU cold-expert fallback for `UnifiedMoeLayer::Tiered` (defaults to `false`, GPU-only).
///
/// Enabled when `TLLM_MOE_CPU_FALLBACK` is set to a non-empty value other than `"0"`, or when
/// `TLLM_MOE_NO_CPU_FALLBACK` is explicitly set to `"0"`. Defaults to `false` because live
/// head-to-head A/B testing on `dsc-llmnode3` (`GLM-5.3-Flash`, 4× RTX A5000 + 2× Xeon E5-2697A v4)
/// measured GPU-only faster at every batch (`B=1: 7.5 vs 5.5`, `B=5: 20.7 vs 13.2`,
/// `B=32: 32.9 vs 16.6 tok/s`).
pub fn cpu_fallback_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("TLLM_MOE_NO_CPU_FALLBACK").is_ok_and(|v| v == "0")
            || std::env::var("TLLM_MOE_CPU_FALLBACK").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// Enumerate one representative logical CPU ID per physical core on Linux, sorted by
/// `(physical_package_id, core_id)` so workers `0..N/2` sit on NUMA socket 0 and workers
/// `N/2..N` sit on NUMA socket 1 without colliding on SMT sibling hyperthreads.
pub fn detect_physical_core_ids() -> Vec<usize> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
            let mut pairs: Vec<(u32, u32, usize)> = Vec::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(s) = name.to_str() else { continue };
                let Some(rest) = s.strip_prefix("cpu") else { continue };
                if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                    continue;
                }
                let Ok(cpu_id) = rest.parse::<usize>() else { continue };
                let topo = entry.path().join("topology");
                let pkg = std::fs::read_to_string(topo.join("physical_package_id"))
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok());
                let core =
                    std::fs::read_to_string(topo.join("core_id")).ok().and_then(|v| v.trim().parse::<u32>().ok());
                if let (Some(p), Some(c)) = (pkg, core) {
                    pairs.push((p, c, cpu_id));
                }
            }
            if !pairs.is_empty() {
                pairs.sort_unstable();
                let mut out: Vec<usize> = Vec::new();
                let mut last: Option<(u32, u32)> = None;
                for (p, c, cpu_id) in pairs {
                    if last != Some((p, c)) {
                        last = Some((p, c));
                        out.push(cpu_id);
                    }
                }
                if !out.is_empty() {
                    return out;
                }
            }
        }
    }
    Vec::new()
}

/// Pin the calling OS thread to a single logical CPU core on Linux (best-effort; silently ignored
/// if affinity is disabled via `TLLM_MOE_CPU_PIN=0` or restricted by cgroups).
#[cfg(target_os = "linux")]
fn pin_current_thread_to_cpu(cpu_id: usize) {
    if std::env::var("TLLM_MOE_CPU_PIN").is_ok_and(|v| v == "0") {
        return;
    }
    const CPU_SET_WORDS: usize = 16; // 1024 CPUs
    let word = cpu_id / (usize::BITS as usize);
    let bit = cpu_id % (usize::BITS as usize);
    if word >= CPU_SET_WORDS {
        return;
    }
    let mut mask = [0usize; CPU_SET_WORDS];
    mask[word] = 1usize << bit;
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
    }
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — bounded Linux thread-affinity syscall
    let _ = unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) };
}

#[cfg(not(target_os = "linux"))]
fn pin_current_thread_to_cpu(_cpu_id: usize) {}

/// Detect physical CPU core count on Linux via `/sys/devices/system/cpu/cpu*/topology`,
/// falling back to `available_parallelism() / 2` (minimum `1`).
pub fn detect_physical_cores() -> usize {
    let ids = detect_physical_core_ids();
    if !ids.is_empty() {
        return ids.len();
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
    stride: usize,
}

// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — immutable job descriptor shared strictly within one `job_gen` while caller blocks until `pending == 0`
unsafe impl Send for CpuMoeJob {}
// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — immutable job descriptor shared strictly within one `job_gen` while caller blocks until `pending == 0`
unsafe impl Sync for CpuMoeJob {}

struct CpuMoePoolInner {
    job_gen: AtomicU64,
    job: UnsafeCell<CpuMoeJob>,
    next_item: AtomicUsize,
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
    /// Create a new pool with up to `n_threads` total participating threads (caller + workers),
    /// pinning each worker to its own physical core (NUMA-socket-grouped on dual-socket Xeon hosts).
    pub fn new(n_threads: usize) -> Self {
        let target = n_threads.max(1);
        let core_ids = detect_physical_core_ids();
        let inner = Arc::new(CpuMoePoolInner {
            job_gen: AtomicU64::new(0),
            job: UnsafeCell::new(CpuMoeJob {
                data: std::ptr::null(),
                func: cpu_moe_noop,
                n_items: 0,
                n_threads: 1,
                stride: 1,
            }),
            next_item: AtomicUsize::new(0),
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
            let pin_cpu = if core_ids.len() >= target { Some(core_ids[tid]) } else { None };
            let handle = std::thread::Builder::new().name(format!("tllm-moe-cpu-{tid}")).spawn(move || {
                if let Some(cpu) = pin_cpu {
                    pin_current_thread_to_cpu(cpu);
                }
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

    /// Execute `f(start, end)` over disjoint subranges partitioning `0..n_items` using lock-free
    /// dynamic work-stealing across physical cores so heterogeneous multi-token jobs never stall
    /// on a straggler core.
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
        let stride = (n_items / (active_threads * 4)).max(1);
        let job = CpuMoeJob {
            data: (&f as *const F) as *const c_void,
            func: cpu_moe_trampoline::<F>,
            n_items,
            n_threads: active_threads,
            stride,
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — exclusive writer under `call_lock`, published via `job_gen` SeqCst store below
        unsafe {
            *self.inner.job.get() = job;
        }
        self.inner.next_item.store(0, Ordering::Relaxed);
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
        loop {
            let start = self.inner.next_item.fetch_add(stride, Ordering::Relaxed);
            if start >= n_items {
                break;
            }
            let end = (start + stride).min(n_items);
            f(start, end);
        }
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
            let stride = job.stride.max(1);
            loop {
                let start = inner.next_item.fetch_add(stride, Ordering::Relaxed);
                if start >= job.n_items {
                    break;
                }
                let end = (start + stride).min(job.n_items);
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
        let p0_ptrs_staged = s.alloc_zeros::<u64>(n_experts)?;
        let p1_ptrs_staged = s.alloc_zeros::<u64>(n_experts)?;
        let p2_ptrs_staged = (b2 > 0).then(|| s.alloc_zeros::<u64>(n_experts)).transpose()?;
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
            native_raw: None,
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
            p0_ptrs_staged,
            p1_ptrs_staged,
            p2_ptrs_staged,
            staged_ptrs_active: false,
            staged_has_perm_update: false,
            h2d,
            tbl_p0_pinned: sync.tbl_p0_pinned,
            tbl_p1_pinned: sync.tbl_p1_pinned,
            tbl_p2_pinned: sync.tbl_p2_pinned,
            tbl_ring_idx: 0,
            tbl_slot_used: [false; 2],
            h2d_events: sync.h2d_events,
            last_h2d_ev_idx: std::sync::atomic::AtomicUsize::new(0),
            h2d_pending: std::sync::atomic::AtomicBool::new(false),
            scratch_banks: [None, None],
            scratch_state: ScratchBankState::new(),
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
        let p0_ptrs_staged = s.alloc_zeros::<u64>(n_experts)?;
        let p1_ptrs_staged = s.alloc_zeros::<u64>(n_experts)?;
        let p2_ptrs_staged = (b2 > 0).then(|| s.alloc_zeros::<u64>(n_experts)).transpose()?;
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
            native_raw: None,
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
            p0_ptrs_staged,
            p1_ptrs_staged,
            p2_ptrs_staged,
            staged_ptrs_active: false,
            staged_has_perm_update: false,
            h2d,
            tbl_p0_pinned: sync.tbl_p0_pinned,
            tbl_p1_pinned: sync.tbl_p1_pinned,
            tbl_p2_pinned: sync.tbl_p2_pinned,
            tbl_ring_idx: 0,
            tbl_slot_used: [false; 2],
            h2d_events: sync.h2d_events,
            last_h2d_ev_idx: std::sync::atomic::AtomicUsize::new(0),
            h2d_pending: std::sync::atomic::AtomicBool::new(false),
            scratch_banks: [None, None],
            scratch_state: ScratchBankState::new(),
        }))
    }

    /// Build a zero-copy tiered matrix backed by compact native GGUF bytes in pinned host RAM
    /// for local experts `[e_lo, e_hi)`, transferring native bytes over PCIe and repacking on GPU
    /// straight into the VRAM slot pool.
    #[allow(clippy::too_many_arguments)]
    pub fn from_tiered_native_pinned_sharded(
        s: &Arc<CudaStream>,
        h2d: Arc<CudaStream>,
        w4k: Arc<W4MarlinKernels>,
        ty: GgmlType,
        n_in: usize,
        n_out: usize,
        n_experts: usize,
        e_lo: usize,
        e_hi: usize,
        n_slots: usize,
        raw_host: PinnedPlane,
    ) -> Result<Self> {
        Ok(Self::Tiered(TieredI8Matrix::from_tiered_native_pinned_sharded(
            s, h2d, w4k, ty, n_in, n_out, n_experts, e_lo, e_hi, n_slots, raw_host,
        )?))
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
        let p0_ptrs_staged = s.alloc_zeros::<u64>(n_experts)?;
        let p1_ptrs_staged = s.alloc_zeros::<u64>(n_experts)?;
        let p2_ptrs_staged = (b2 > 0).then(|| s.alloc_zeros::<u64>(n_experts)).transpose()?;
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
            native_raw: None,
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
            p0_ptrs_staged,
            p1_ptrs_staged,
            p2_ptrs_staged,
            staged_ptrs_active: false,
            staged_has_perm_update: false,
            h2d,
            tbl_p0_pinned: sync.tbl_p0_pinned,
            tbl_p1_pinned: sync.tbl_p1_pinned,
            tbl_p2_pinned: sync.tbl_p2_pinned,
            tbl_ring_idx: 0,
            tbl_slot_used: [false; 2],
            h2d_events: sync.h2d_events,
            last_h2d_ev_idx: std::sync::atomic::AtomicUsize::new(0),
            h2d_pending: std::sync::atomic::AtomicBool::new(false),
            scratch_banks: [None, None],
            scratch_state: ScratchBankState::new(),
        }))
    }

    /// Actual host-to-device PCIe transfer size in bytes for a single expert (`0` for `Resident`).
    #[inline]
    pub fn host_transfer_bytes(&self) -> usize {
        match self {
            Self::Resident(_) => 0,
            Self::Tiered(t) => t.host_transfer_bytes(),
        }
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
        if let Some(ref mut raw) = t.native_raw {
            // Prepare all native loads first (bounds checks, stale-owner clearing, host ptr tables)
            // so DMA and repack can run in two strictly separated bursts per batch.
            let mut pending: Vec<(usize, u64, u64, u64)> = Vec::with_capacity(loads.len());
            for &(eid, slot) in loads {
                if eid >= n_experts {
                    continue;
                }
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
                let raw_off = TieredI8Matrix::shard_plane_offset(e_lo, e_hi, eid, raw.expert_bytes)?;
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
                if let Some(ref mut tbl2) = t.p2_host_tbl {
                    tbl2[eid] = p2_addr;
                }
                t.p0_host_tbl[eid] = p0_addr;
                t.p1_host_tbl[eid] = p1_addr;
                pending.push((raw_off, p0_addr, p1_addr, p2_addr));
            }
            if !pending.is_empty() {
                let n_slots = dst_len0.checked_div(b0).unwrap_or(NATIVE_RAW_BATCH_CAP);
                let batch_cap = n_slots.clamp(1, NATIVE_RAW_BATCH_CAP);
                let want_tmps = pending.len().min(batch_cap);
                while raw.gpu_tmps.len() < want_tmps {
                    // Require >= 6 GiB free VRAM before lazily growing per-matrix staging buffers
                    // so dynamic B=32 KDA/KV sequence state headroom is never stolen during B=1..5.
                    let free_ok = cudarc::driver::result::mem_get_info()
                        .map(|(free, _)| free >= raw.expert_bytes.saturating_mul(2).saturating_add(6usize << 30))
                        .unwrap_or(false);
                    if !free_ok {
                        break;
                    }
                    let Ok(buf) = t.h2d.alloc_zeros::<u8>(raw.expert_bytes) else {
                        break;
                    };
                    raw.gpu_tmps.push(buf);
                }
                let batch_cap = raw.gpu_tmps.len().max(1);
                for (start, end) in native_raw_batch_ranges(pending.len(), batch_cap) {
                    let chunk = &pending[start..end];
                    // Pass 1 (DMA ONLY): burst all compact H2D copies back-to-back with zero kernels interleaved.
                    for (bi, &(raw_off, _, _, _)) in chunk.iter().enumerate() {
                        let tmp = &mut raw.gpu_tmps[bi];
                        let tmp_len = tmp.len();
                        let (tmp_ptr, _wt) = tmp.device_ptr_mut(&t.h2d);
                        h2d_copy_pinned_async(&t.h2d, &raw.host, raw_off, raw.expert_bytes, tmp_ptr, 0, tmp_len)?;
                        drop(_wt);
                    }
                    // Pass 2 (COMPUTE ONLY): repack all staged raw experts into their destination VRAM slots.
                    for (bi, &(_, p0_addr, p1_addr, p2_addr)) in chunk.iter().enumerate() {
                        raw.w4k.repack_i8tc_into(
                            &t.h2d,
                            &raw.gpu_tmps[bi],
                            p0_addr,
                            p1_addr,
                            (b2 > 0).then_some(p2_addr),
                            raw.ty,
                            t.n_in,
                            t.n_out,
                        )?;
                    }
                }
                queued = true;
            }
        } else {
            for &(eid, slot) in loads {
                if eid >= n_experts {
                    continue;
                }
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
                let off0 = TieredI8Matrix::shard_plane_offset(e_lo, e_hi, eid, b0)?;
                let off1 = TieredI8Matrix::shard_plane_offset(e_lo, e_hi, eid, b1)?;
                let off2 = if b2 > 0 { Some(TieredI8Matrix::shard_plane_offset(e_lo, e_hi, eid, b2)?) } else { None };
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
        t.wait_loads(compute)
    }

    /// Device base pointers `(p0, p1, p2)` for scratch bank `bank_idx`, or `None` for `Resident`
    /// matrices or unallocated/out-of-bounds banks.
    #[inline]
    pub fn scratch_device_ptrs(&self, bank_idx: usize) -> Option<(u64, u64, u64)> {
        match self {
            Self::Resident(_) => None,
            Self::Tiered(t) => t.scratch_device_ptrs(bank_idx),
        }
    }

    /// Async H2D cold fetch of `eid` into non-evicting scratch bank `bank_idx` on `Tiered` matrices.
    pub fn stage_to_scratch(&mut self, stream: &Arc<CudaStream>, eid: usize, bank_idx: usize) -> Result<()> {
        match self {
            Self::Resident(_) => bail!("UnifiedI8Matrix::stage_to_scratch called on Resident matrix"),
            Self::Tiered(t) => t.stage_to_scratch(stream, eid, bank_idx),
        }
    }

    /// Insert a GPU-only wait on `compute` for scratch bank `bank_idx`'s pending H2D transfer.
    pub fn wait_scratch(&self, compute: &Arc<CudaStream>, bank_idx: usize) -> Result<()> {
        match self {
            Self::Resident(_) => Ok(()),
            Self::Tiered(t) => t.wait_scratch(compute, bank_idx),
        }
    }

    /// Record a release event on `stream` after a kernel finishes reading scratch bank `bank_idx`.
    pub fn record_scratch_release(&mut self, stream: &Arc<CudaStream>, bank_idx: usize) -> Result<()> {
        match self {
            Self::Resident(_) => Ok(()),
            Self::Tiered(t) => t.record_scratch_release(stream, bank_idx),
        }
    }

    /// Promote a scratch-staged expert into permanent VRAM slot `dst_slot` via async D2D copy.
    pub fn swap_from_scratch(
        &mut self,
        stream: &Arc<CudaStream>,
        eid: usize,
        dst_slot: usize,
        bank_idx: usize,
    ) -> Result<()> {
        match self {
            Self::Resident(_) => bail!("UnifiedI8Matrix::swap_from_scratch called on Resident matrix"),
            Self::Tiered(t) => t.swap_from_scratch(stream, eid, dst_slot, bank_idx),
        }
    }

    /// 3-pass full-duplex promotion pipelining helper (`Resident` is an instant no-op).
    pub fn stage_loads_fullduplex(
        &mut self,
        compute: &Arc<CudaStream>,
        evict_stream: Option<&Arc<CudaStream>>,
        loads: &mut [FullDuplexLoad<'_>],
    ) -> Result<bool> {
        let Self::Tiered(t) = self else {
            return Ok(false);
        };
        t.stage_loads_fullduplex(compute, evict_stream, loads)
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
        self.launch_with_world(
            k, s, m, out, act_q8, eids, tiles, tmeta, perm, weights, top_k, max_tiles, x_per_pair, accum_out, 1,
        )
    }

    /// True iff this matrix stores compact native GGUF bytes in pinned host RAM.
    #[inline]
    pub fn is_native_raw(&self) -> bool {
        matches!(self, Self::Tiered(t) if t.is_native_raw())
    }

    /// Read-only view of one expert's compact native GGUF bytes in pinned host RAM (if backed by `native_raw`).
    #[inline]
    pub fn host_native_expert(&self, eid: usize) -> Option<(GgmlType, &[u8])> {
        match self {
            Self::Resident(_) => None,
            Self::Tiered(t) => t.host_native_expert(eid),
        }
    }

    /// Non-blocking `cuEventQuery` probe on this matrix's H2D stream (`false` for `Resident`).
    #[inline]
    pub fn h2d_is_busy(&self) -> bool {
        matches!(self, Self::Tiered(t) if t.h2d_is_busy())
    }

    /// Select staged (`true`) vs committed permanent (`false`) device pointer table for kernel launches.
    #[inline]
    pub fn set_staged_ptrs_active(&mut self, active: bool) {
        if let Self::Tiered(t) = self {
            t.set_staged_ptrs_active(active);
        }
    }

    /// Stage permanent + non-evicting scratch loads into `p{0,1,2}_ptrs_staged` on `h2d`.
    pub fn stage_step_to_staged_async(
        &mut self,
        perm_loads: &[(usize, usize)],
        scratch_loads: &[(usize, usize)],
        arena: Option<&mut TieredScratchArena>,
        bank: usize,
        mat_idx: usize,
    ) -> Result<bool> {
        let Self::Tiered(t) = self else {
            return Ok(false);
        };
        t.stage_step_to_staged_async(perm_loads, scratch_loads, arena, bank, mat_idx)
    }

    /// Finalize miss wave and restore clean permanent-only pointer table in `p{0,1,2}_ptrs`.
    pub fn finish_miss_wave(&mut self, compute: &Arc<CudaStream>, had_scratch: bool) -> Result<()> {
        let Self::Tiered(t) = self else {
            return Ok(());
        };
        t.finish_miss_wave(compute, had_scratch)
    }

    /// Returns the active device pointer tables `(kind, n_in, n_out, p0, p1, p2)` for this matrix.
    #[allow(clippy::type_complexity)]
    pub fn active_ptrs(&self) -> (I8tcKind, usize, usize, &CudaSlice<u64>, &CudaSlice<u64>, Option<&CudaSlice<u64>>) {
        match self {
            Self::Resident(r) => (r.kind, r.n_in, r.n_out, &r.p0_ptrs, &r.p1_ptrs, r.p2_ptrs.as_ref()),
            Self::Tiered(t) if t.staged_ptrs_active => {
                (t.kind, t.n_in, t.n_out, &t.p0_ptrs_staged, &t.p1_ptrs_staged, t.p2_ptrs_staged.as_ref())
            }
            Self::Tiered(t) => (t.kind, t.n_in, t.n_out, &t.p0_ptrs, &t.p1_ptrs, t.p2_ptrs.as_ref()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_with_world(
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
        world: usize,
    ) -> Result<()> {
        let (kind, n_in, n_out, p0, p1, p2) = self.active_ptrs();
        if m == 1 {
            k.launch_m1_with_world(
                s, kind, out, act_q8, eids, p0, p1, p2, weights, n_in, n_out, top_k, x_per_pair, accum_out, world,
            )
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

    /// Non-blocking `cuEventQuery` probe across `gate`, `up`, and `down`: returns `true` iff any
    /// matrix's async H2D batch is still running (`CUDA_ERROR_NOT_READY`).
    pub fn h2d_is_busy(&self) -> bool {
        self.gate.as_ref().is_some_and(UnifiedI8Matrix::h2d_is_busy) || self.up.h2d_is_busy() || self.down.h2d_is_busy()
    }

    /// True iff expert `eid` can execute on CPU via either native `moe_cpu_avx2` compact GGUF bytes
    /// or pinned `(p0, p1, p2)` host planes across all present matrices (`gate`, `up`, `down`).
    pub fn can_cpu_execute(&self, eid: usize) -> bool {
        if self.native_expert_views(eid).is_some() {
            return true;
        }
        let check_i8 = |m: &UnifiedI8Matrix| match m {
            UnifiedI8Matrix::Tiered(t) => t.host_expert_planes(eid).is_some(),
            UnifiedI8Matrix::Resident(_) => false,
        };
        self.gate.as_ref().is_none_or(check_i8) && check_i8(&self.up) && check_i8(&self.down)
    }

    /// Return compact native GGUF views `(gate, up, down)` for `eid` when every present matrix is
    /// `native_raw`-backed with a format supported by [`crate::moe_cpu_avx2`].
    #[allow(clippy::type_complexity)]
    pub fn native_expert_views(
        &self,
        eid: usize,
    ) -> Option<(Option<(GgmlType, &[u8])>, (GgmlType, &[u8]), (GgmlType, &[u8]))> {
        let g = match &self.gate {
            Some(gm) => {
                let (ty, bytes) = gm.host_native_expert(eid)?;
                if !crate::moe_cpu_avx2::native_cpu_supported(ty) {
                    return None;
                }
                Some((ty, bytes))
            }
            None => None,
        };
        let (ut, ub) = self.up.host_native_expert(eid)?;
        let (dt, db) = self.down.host_native_expert(eid)?;
        if !crate::moe_cpu_avx2::native_cpu_supported(ut) || !crate::moe_cpu_avx2::native_cpu_supported(dt) {
            return None;
        }
        Some((g, (ut, ub), (dt, db)))
    }

    /// Enqueue both permanent `perm_loads` and non-evicting `scratch_loads` into `p{0,1,2}_ptrs_staged`
    /// on each matrix's async `h2d` stream so the caller can immediately launch the resident GPU wave
    /// reading `p{0,1,2}_ptrs` with zero data race.
    pub fn stage_step_async(
        &mut self,
        perm_loads: &[(usize, usize)],
        scratch_loads: &[(usize, usize)],
        mut arena: Option<&mut TieredScratchArena>,
    ) -> Result<(bool, usize)> {
        if self.is_resident() || (perm_loads.is_empty() && scratch_loads.is_empty()) {
            return Ok((false, 0));
        }
        let bank = arena.as_ref().map_or(0, |a| a.active_bank());
        let mut any = false;
        if let Some(ref mut g) = self.gate {
            any |= g.stage_step_to_staged_async(perm_loads, scratch_loads, arena.as_deref_mut(), bank, 0)?;
        }
        any |= self.up.stage_step_to_staged_async(perm_loads, scratch_loads, arena.as_deref_mut(), bank, 1)?;
        any |= self.down.stage_step_to_staged_async(perm_loads, scratch_loads, arena.as_deref_mut(), bank, 2)?;
        if !scratch_loads.is_empty() {
            if let Some(ar) = arena {
                ar.state.mark_staged(bank, scratch_loads.len())?;
            }
        }
        Ok((any, bank))
    }

    /// Switch kernel launches between committed permanent pointers (`false`) and staged miss pointers (`true`).
    #[inline]
    pub fn set_staged_ptrs_active(&mut self, active: bool) {
        if let Some(ref mut g) = self.gate {
            g.set_staged_ptrs_active(active);
        }
        self.up.set_staged_ptrs_active(active);
        self.down.set_staged_ptrs_active(active);
    }

    /// Restore clean permanent-only pointer tables and record scratch bank release after the miss wave.
    pub fn finish_miss_wave(
        &mut self,
        compute: &Arc<CudaStream>,
        arena: Option<&mut TieredScratchArena>,
        bank: usize,
        had_scratch: bool,
    ) -> Result<()> {
        if let Some(ref mut g) = self.gate {
            g.finish_miss_wave(compute, had_scratch)?;
        }
        self.up.finish_miss_wave(compute, had_scratch)?;
        self.down.finish_miss_wave(compute, had_scratch)?;
        if had_scratch {
            if let Some(ar) = arena {
                ar.record_release_and_flip(compute, bank)?;
            }
        }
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
                scratch_load: Vec::new(),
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

    #[test]
    fn buddyinfo_hugepages_check() {
        // DMA/DMA32 have order-9/10 pages, but Normal is fragmented to zero >=2 MiB blocks.
        let fragmented = "\
Node 0, zone      DMA      0      0      0      0      0      0      0      0      2      1      3
Node 0, zone    DMA32      2      4      2      3      5      4      3      2      1      4      5
Node 0, zone   Normal    120     95     60     40     30     20     12      8      5      0      0
";
        assert!(buddyinfo_has_hugepages(fragmented, 0));
        assert!(!buddyinfo_has_hugepages(fragmented, 1));
        assert!(!buddyinfo_has_hugepages("", 1));
        assert!(!buddyinfo_has_hugepages("Node 0, zone Normal 1 2 3\n", 1));

        // Normal has 4 order-9 (4 * 2 MiB) + 3 order-10 (6 * 2 MiB) = 10 ready 2 MiB pages.
        let ready = "\
Node 0, zone      DMA      0      0      0      0      0      0      0      0      0      0      0
Node 0, zone   Normal     10      8      6      4      2      1      0      0      0      4      3
";
        assert!(buddyinfo_has_hugepages(ready, 10));
        assert!(!buddyinfo_has_hugepages(ready, 11));

        // Movable zone contributes ready hugepages across NUMA nodes.
        let numa_movable = "\
Node 0, zone   Normal     10      8      6      4      2      1      0      0      0      1      0
Node 1, zone  Movable     10      8      6      4      2      1      0      0      0      2      1
";
        assert!(buddyinfo_has_hugepages(numa_movable, 5));
        assert!(!buddyinfo_has_hugepages(numa_movable, 6));
    }

    #[test]
    fn host_alloc_kind_and_mmap_pin_lengths() {
        let mib = 1024 * 1024usize;
        assert_eq!(mmap_pin_lengths(256 * mib), Some((256 * mib, 258 * mib)));
        let (reg_len, mmap_len) = mmap_pin_lengths(256 * mib + 1).expect("2 MiB-rounded lengths");
        assert_eq!(reg_len, 258 * mib);
        assert_eq!(mmap_len, 260 * mib);
        assert!(reg_len.is_multiple_of(HUGE_PAGE_BYTES));
        // Worst-case alignment shift (< 2 MiB) still fits strictly inside mmap_len.
        assert!((HUGE_PAGE_BYTES - 1) + reg_len < mmap_len);
        assert_eq!(mmap_pin_lengths(usize::MAX), None);

        let base = std::ptr::dangling_mut::<u8>();
        let mmap_kind = HostAllocKind::MmapRegistered { mmap_base: base, mmap_len };
        assert_eq!(HostAllocKind::Heap, HostAllocKind::Heap);
        assert_ne!(HostAllocKind::Heap, HostAllocKind::CudaHostAlloc);
        assert_ne!(HostAllocKind::CudaHostAlloc, mmap_kind);
        assert_eq!(mmap_kind, HostAllocKind::MmapRegistered { mmap_base: base, mmap_len });
        assert_ne!(mmap_kind, HostAllocKind::MmapRegistered { mmap_base: base, mmap_len: reg_len });

        // SAFETY: null pointer short-circuits before any driver/munmap call.
        unsafe {
            free_host_alloc(std::ptr::null_mut(), HostAllocKind::Heap);
            free_host_alloc(std::ptr::null_mut(), HostAllocKind::CudaHostAlloc);
            free_host_alloc(std::ptr::null_mut(), mmap_kind);
        }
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

    #[test]
    fn tiered_scratch_bank_state_invariants_and_bounds() {
        let mut st = ScratchBankState::new();
        assert_eq!(st.active_bank(), 0);
        assert!(!st.is_allocated(0).unwrap());
        assert!(!st.is_allocated(1).unwrap());
        assert_eq!(st.staged_eid(0).unwrap(), None);
        assert_eq!(st.staged_eid(1).unwrap(), None);

        // Out-of-bounds bank indices must fail loudly everywhere.
        assert!(validate_scratch_bank_idx(SCRATCH_BANKS).is_err());
        assert!(validate_scratch_bank_idx(99).is_err());
        assert!(st.is_allocated(2).is_err());
        assert!(st.mark_allocated(2).is_err());
        assert!(st.staged_eid(2).is_err());
        assert!(st.record_stage(2, 0, true).is_err());
        assert!(st.validate_swap(2, 0, 0, 4).is_err());
        assert!(st.invalidate(2).is_err());

        // Bank flip alternates cleanly between 0 and 1.
        assert_eq!(st.flip_bank(), 1);
        assert_eq!(st.active_bank(), 1);
        assert_eq!(st.flip_bank(), 0);
        assert_eq!(st.active_bank(), 0);

        // swap_from_scratch must reject unallocated bank, empty bank, wrong eid, or bad dst_slot.
        assert!(st.validate_swap(0, 7, 0, 4).is_err());
        st.mark_allocated(0).unwrap();
        assert!(st.validate_swap(0, 7, 0, 4).is_err());
        st.record_stage(0, 7, true).unwrap();
        assert!(st.is_allocated(0).unwrap());
        assert!(!st.is_allocated(1).unwrap()); // lazy: bank 1 stays unallocated
        assert_eq!(st.staged_eid(0).unwrap(), Some(7));
        assert!(st.h2d_inflight(0).unwrap());
        assert!(!st.d2d_inflight(0).unwrap());
        assert!(st.validate_swap(0, 8, 0, 4).is_err()); // wrong eid
        assert!(st.validate_swap(0, 7, 4, 4).is_err()); // dst_slot out of bounds
        assert!(st.validate_swap(0, 7, 0, 0).is_err()); // zero-slot pool

        // Valid promotion clears h2d_inflight and marks d2d_inflight while retaining staged_eid.
        st.validate_swap(0, 7, 3, 4).unwrap();
        st.record_swap(0, true).unwrap();
        assert!(!st.h2d_inflight(0).unwrap());
        assert!(st.d2d_inflight(0).unwrap());
        assert_eq!(st.staged_eid(0).unwrap(), Some(7));

        // Re-staging on bank 0 resets d2d_inflight and updates staged_eid; invalidate clears state.
        st.record_stage(0, 11, false).unwrap();
        assert!(!st.h2d_inflight(0).unwrap());
        assert!(!st.d2d_inflight(0).unwrap());
        assert_eq!(st.staged_eid(0).unwrap(), Some(11));
        st.invalidate(0).unwrap();
        assert_eq!(st.staged_eid(0).unwrap(), None);
        assert!(st.is_allocated(0).unwrap());
    }

    #[test]
    fn fullduplex_chunking_passes_and_d2h_bounds() {
        // Chunking avoids tiny calls for <= 2 MiB planes and splits > 2 MiB into 1 MiB pieces.
        assert!(h2d_chunk_ranges(0).is_empty());
        assert_eq!(h2d_chunk_ranges(1), vec![(0, 1)]);
        assert_eq!(h2d_chunk_ranges(H2D_CHUNK_THRESHOLD_BYTES), vec![(0, H2D_CHUNK_THRESHOLD_BYTES)]);
        assert_eq!(
            h2d_chunk_ranges(H2D_CHUNK_THRESHOLD_BYTES + 1),
            vec![(0, H2D_CHUNK_BYTES), (H2D_CHUNK_BYTES, H2D_CHUNK_BYTES), (2 * H2D_CHUNK_BYTES, 1)]
        );
        let five_megs_plus = 5 * H2D_CHUNK_BYTES + 7;
        let chunks = h2d_chunk_ranges(five_megs_plus);
        assert_eq!(chunks.len(), 6);
        assert_eq!(chunks.last(), Some(&(5 * H2D_CHUNK_BYTES, 7)));
        let covered: usize = chunks.iter().map(|&(_, n)| n).sum();
        assert_eq!(covered, five_megs_plus);

        // 3-pass ordering: all D2Hs first, independent H2Ds second, dependent H2Ds third.
        let (p1, p2, p3) = partition_fullduplex_passes(&[true, false, false, true, false]);
        assert_eq!(p1, vec![0, 3]);
        assert_eq!(p2, vec![1, 2, 4]);
        assert_eq!(p3, vec![0, 3]);

        // D2H bounds checks reject short host destination, OOB slot, and overflow.
        assert_eq!(validate_d2h_copy_bounds(0x1000, 0, 0, 0, 0).unwrap(), None);
        assert_eq!(validate_d2h_copy_bounds(0x1000, 64, 128, 32, 32).unwrap(), Some(0x1040));
        assert!(validate_d2h_copy_bounds(0x1000, 64, 128, 32, 31).is_err());
        assert!(validate_d2h_copy_bounds(0x1000, 100, 128, 32, 64).is_err());
        assert!(validate_d2h_copy_bounds(u64::MAX, 1, 128, 8, 8).is_err());
        assert!(validate_d2h_copy_bounds(0x1000, usize::MAX, 128, 1, 1).is_err());
    }

    #[test]
    fn native_raw_batch_ranges_chunks_correctly() {
        assert!(native_raw_batch_ranges(0, NATIVE_RAW_BATCH_CAP).is_empty());
        assert_eq!(native_raw_batch_ranges(1, NATIVE_RAW_BATCH_CAP), vec![(0, 1)]);
        assert_eq!(native_raw_batch_ranges(8, NATIVE_RAW_BATCH_CAP), vec![(0, 8)]);
        assert_eq!(native_raw_batch_ranges(9, NATIVE_RAW_BATCH_CAP), vec![(0, 8), (8, 9)]);
        assert_eq!(native_raw_batch_ranges(17, NATIVE_RAW_BATCH_CAP), vec![(0, 8), (8, 16), (16, 17)]);
        // Degenerate cap=0 falls back to step=1 instead of looping.
        assert_eq!(native_raw_batch_ranges(2, 0), vec![(0, 1), (1, 2)]);
    }

    #[test]
    fn cpu_fallback_defaults_false_for_doc_consistency() {
        // Only run default check when neither env var is explicitly set in the caller shell.
        if std::env::var_os("TLLM_MOE_CPU_FALLBACK").is_none() && std::env::var_os("TLLM_MOE_NO_CPU_FALLBACK").is_none()
        {
            assert!(!cpu_fallback_enabled());
        }
    }

    #[test]
    fn bus_share_tuner_converges_both_regimes_and_pure_gpu_exit() {
        // Disabled tuner (TLLM_MOE_HYBRID=0) always stays pure GPU-only with zero probes.
        let off = BusShareTuner::new(false);
        assert_eq!(off.split(1, 6, 6), (6, false));
        assert_eq!(off.current_share(1), 1.0);

        // Enabled tuner starts at BUS_SHARE_INIT (0.75): lone misses use parallel PCIe until
        // paired observations prove PCIe is slower, while multi-miss steps probe >= 1 CPU miss.
        let mut tuner = BusShareTuner::new(true);
        assert_eq!(tuner.split(1, 1, 1), (1, false));
        let (gpu0, obs0) = tuner.split(1, 6, 6);
        assert!((1..6).contains(&gpu0), "expected hybrid probe split, got gpu={gpu0}");
        assert!(obs0);

        // Scenario A (regime 0, rows=1): PCIe is busy -> share steps down until floor BUS_SHARE_MIN,
        // and once below BUS_SHARE_SINGLE lone misses route to CPU too.
        for _ in 0..30 {
            tuner.observe(1, true);
        }
        assert!(tuner.current_share(1) <= BUS_SHARE_MIN + 1e-5);
        assert_eq!(tuner.split(1, 1, 1), (0, false));
        // Regime 1 (rows=8) must remain completely independent at BUS_SHARE_INIT!
        assert!((tuner.current_share(8) - BUS_SHARE_INIT).abs() < 1e-6);

        // Scenario B (regime 1, rows=8): PCIe finishes before CPU (`bus_busy=false`) -> rapidly
        // converges to pure GPU-only (`share >= 0.995`, zero CPU misses, zero probes).
        for _ in 0..6 {
            tuner.observe(8, false);
        }
        assert!(tuner.current_share(8) >= 0.995);
        assert_eq!(tuner.split(8, 8, 8), (8, false));
    }

    #[test]
    fn slot_tracker_scratch_hysteresis_prevents_cold_thrashing() {
        let mut tr = SlotTracker::new(8, 2, TieredSlotPolicy { gpu_only: true, ..Default::default() });
        tr.set_scratch_cap(4);

        // Fill the 2 permanent slots cleanly via free slots.
        let p0 = tr.plan_step(&[0, 1]);
        assert_eq!(p0.load.len(), 2);
        assert!(p0.scratch_load.is_empty());

        // Warm experts 0 and 1 once more (`use_count = 2.0`).
        let p1 = tr.plan_step(&[0, 1]);
        assert_eq!(p1.active_resident.len(), 2);
        assert!(p1.load.is_empty());
        assert!(p1.scratch_load.is_empty());

        // Cold one-off misses 2 and 3 (`use_count = 1.0 <= 2.0 * 1.0 + 1.0`) must stream through
        // non-evicting `scratch_load` without evicting warm permanent experts 0 or 1!
        let p2 = tr.plan_step(&[2, 3]);
        assert!(p2.load.is_empty(), "cold misses must not evict warm permanent slots");
        assert_eq!(p2.scratch_load, vec![(2, 0), (3, 1)]);
        assert!(tr.resident_slot(0).is_some());
        assert!(tr.resident_slot(1).is_some());
        assert_eq!(tr.evictions, 0);

        // Repeatedly hit expert 2 until its `use_count` strictly beats `victim * 1.0 + 1.0` -> promoted!
        let mut promoted = false;
        for _ in 0..5 {
            let p = tr.plan_step(&[2]);
            if p.load.iter().any(|&(e, _)| e == 2) {
                promoted = true;
                break;
            }
        }
        assert!(promoted, "repeatedly hot expert 2 must earn permanent slot promotion");
        assert!(tr.resident_slot(2).is_some());
        assert_eq!(tr.evictions, 1);

        // Explicit GPU budget splits misses cleanly between scratch/GPU and CPU fallback.
        let mut tr_hyb = SlotTracker::new(8, 2, TieredSlotPolicy { gpu_only: false, ..Default::default() });
        let _ = tr_hyb.plan_step_with_budget(&[0, 1], Some(2), 4);
        let p_hyb = tr_hyb.plan_step_with_budget(&[0, 2, 3, 4], Some(2), 4);
        assert_eq!(p_hyb.active_resident.len(), 1);
        assert_eq!(p_hyb.scratch_load.len(), 2);
        assert_eq!(p_hyb.cpu_fallback, vec![4]);
    }

    #[test]
    fn scratch_arena_state_double_buffering_and_bounds() {
        let mut st = ScratchArenaState::new(4);
        assert_eq!(st.cap(), 4);
        assert_eq!(st.active_bank(), 0);
        assert!(!st.release_pending(0).unwrap());
        assert!(st.validate_slots(0, &[(10, 0), (11, 3)]).is_ok());
        assert!(st.validate_slots(0, &[(10, 4)]).is_err());
        assert!(st.validate_slots(2, &[(10, 0)]).is_err());
        st.mark_staged(0, 2).unwrap();
        st.mark_released(0, true).unwrap();
        assert!(st.release_pending(0).unwrap());
        assert_eq!(st.flip_bank(), 1);
        assert!(!st.release_pending(1).unwrap());
        assert_eq!(st.flip_bank(), 0);
    }

    #[test]
    fn residency_aware_hybrid_policy_and_work_stealing_pool() {
        assert!(!resolve_hybrid_for_residency(MoeHybridPolicy::ForceOff, 0.25));
        assert!(resolve_hybrid_for_residency(MoeHybridPolicy::ForceOn, 0.95));
        assert!(resolve_hybrid_for_residency(MoeHybridPolicy::Auto, 0.33));
        assert!(resolve_hybrid_for_residency(MoeHybridPolicy::Auto, 0.69));
        assert!(!resolve_hybrid_for_residency(MoeHybridPolicy::Auto, MOE_HYBRID_AUTO_MAX_RESIDENCY));
        assert!(!resolve_hybrid_for_residency(MoeHybridPolicy::Auto, 0.82));

        let pool = CpuMoePool::new(4);
        let hits: Vec<std::sync::atomic::AtomicUsize> =
            (0..64).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
        pool.parallel_for(hits.len(), |start, end| {
            for hit in &hits[start..end] {
                hit.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        });
        assert!(hits.iter().all(|h| h.load(std::sync::atomic::Ordering::Relaxed) == 1));
    }
}
