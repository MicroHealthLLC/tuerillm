//! Strata-style Tiered MoE VRAM + Pinned-Host RAM Expert Cache (`ExpertBank`).
//!
//! Large Mixture-of-Experts checkpoints (e.g. NemoChonk 95B/422B, DeepSeek-V3/R1, Qwen3-235B-A22B,
//! Mixtral-8x22B) spend 80–95% of their total footprint in 3-D routed expert tensors while only
//! activating `k << E` experts per token (e.g. `10 / 512` or `8 / 256`).
//!
//! - When `vram_expert_budget == 0` or the full expert set fits within budget, [`ExpertBank`]
//!   keeps all experts resident in GPU VRAM (`Resident`) with zero lookup overhead.
//! - When [`tllm_core::planner::Strategy::TieredExperts`] is active (or routed experts exceed the
//!   VRAM budget), [`ExpertBank`] allocates a bounded LRU pool of reusable GPU VRAM expert slots,
//!   pins the compressed GGUF expert slices in page-locked host RAM (`cuMemHostAlloc` with graceful
//!   fallback if OS `RLIMIT_MEMLOCK` is low), and streams cache-miss experts over a dedicated
//!   asynchronous H2D `CudaStream` with router-guided prefetching.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use anyhow::{bail, Result};
use cudarc::driver::{sys as cu, CudaContext, CudaSlice, CudaStream};
use tllm_core::ops;
use tllm_gguf::{GgmlType, Gguf};

use crate::ptx::Kernels;
use crate::quant::{IsqMode, QuantWeight};
use crate::unified_moe::{free_host_alloc, try_alloc_mmap_pinned, HostAllocKind};

/// Page-locked (pinned) or fallback heap host buffer holding `n_experts * bytes_per_expert` bytes.
///
/// On Linux for buffers `>= 256 MiB`, uses 2 MiB-aligned anonymous `mmap` + conditional
/// `madvise(MADV_HUGEPAGE)` + `cuMemHostRegister_v2` to avoid `kcompactd` freezes, falling back
/// cleanly to `cuMemHostAlloc` and then heap `Vec<u8>` (MIT-attributed: `tandem.cpp`
/// `ggml/src/ggml-cuda/ggml-cuda.cu:2203-2258`).
struct HostExpertSlab {
    ptr: *mut u8,
    len: usize,
    alloc_kind: HostAllocKind,
    fallback: Vec<u8>,
}

// SAFETY: After construction in `HostExpertSlab::from_bytes`, the buffer is strictly read-only
// until `Drop` runs.
unsafe impl Send for HostExpertSlab {}
unsafe impl Sync for HostExpertSlab {}

impl HostExpertSlab {
    fn from_bytes(src: &[u8]) -> Self {
        let len = src.len();
        if len == 0 {
            return Self { ptr: std::ptr::null_mut(), len: 0, alloc_kind: HostAllocKind::Heap, fallback: Vec::new() };
        }
        if crate::driver_present() {
            if let Some((ptr, alloc_kind)) = try_alloc_mmap_pinned(len) {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — copy into registered mmap pinned buffer
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, len);
                }
                return Self { ptr, len, alloc_kind, fallback: Vec::new() };
            }
            let mut raw_ptr: *mut c_void = std::ptr::null_mut();
            // CU_MEMHOSTALLOC_PORTABLE = 0x01 so any CUDA context/stream can DMA from it at full PCIe BW.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host memory alloc/free or bounds-checked slice access
            let res = unsafe { cu::cuMemHostAlloc(&mut raw_ptr, len, cu::CU_MEMHOSTALLOC_PORTABLE) };
            if res == cu::CUresult::CUDA_SUCCESS && !raw_ptr.is_null() {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host memory alloc/free or bounds-checked slice access
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), raw_ptr as *mut u8, len);
                }
                return Self {
                    ptr: raw_ptr as *mut u8,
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

    #[inline]
    fn is_pinned(&self) -> bool {
        !matches!(self.alloc_kind, HostAllocKind::Heap)
    }

    #[inline]
    fn slice(&self, offset: usize, size: usize) -> &[u8] {
        assert!(offset + size <= self.len);
        if self.is_pinned() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host memory alloc/free or bounds-checked slice access
            unsafe { std::slice::from_raw_parts(self.ptr.add(offset), size) }
        } else {
            &self.fallback[offset..offset + size]
        }
    }
}

impl Drop for HostExpertSlab {
    fn drop(&mut self) {
        if self.is_pinned() && !self.ptr.is_null() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host memory free / unregister + munmap
            unsafe {
                free_host_alloc(self.ptr, self.alloc_kind);
            }
        }
    }
}

/// Pure-Rust LRU slot table mapping `0..n_experts` onto `0..n_slots` GPU VRAM cache slots.
#[derive(Debug)]
pub struct LruSlotTable {
    exp_to_slot: Vec<Option<usize>>,
    slot_to_exp: Vec<Option<usize>>,
    slot_tick: Vec<u64>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
}

impl LruSlotTable {
    pub fn new(n_experts: usize, n_slots: usize) -> Self {
        Self {
            exp_to_slot: vec![None; n_experts],
            slot_to_exp: vec![None; n_slots],
            slot_tick: vec![0; n_slots],
            clock: 0,
            hits: 0,
            misses: 0,
        }
    }

    /// Look up `exp` or assign an LRU victim slot (avoiding `pinned_in_step` experts if possible).
    /// Returns `(slot_idx, was_hit)`.
    pub fn acquire(&mut self, exp: usize, pinned_in_step: &[usize]) -> (usize, bool) {
        self.clock += 1;
        if let Some(slot) = self.exp_to_slot[exp] {
            self.slot_tick[slot] = self.clock;
            self.hits += 1;
            return (slot, true);
        }
        self.misses += 1;
        // Prefer an empty slot first, then the oldest unpinned slot, then absolute oldest.
        let victim = (0..self.slot_to_exp.len())
            .find(|&s| self.slot_to_exp[s].is_none())
            .or_else(|| {
                (0..self.slot_to_exp.len())
                    .filter(|&s| self.slot_to_exp[s].is_none_or(|e| !pinned_in_step.contains(&e)))
                    .min_by_key(|&s| self.slot_tick[s])
            })
            .unwrap_or_else(|| (0..self.slot_to_exp.len()).min_by_key(|&s| self.slot_tick[s]).unwrap_or(0));

        if let Some(old_exp) = self.slot_to_exp[victim] {
            self.exp_to_slot[old_exp] = None;
        }
        self.slot_to_exp[victim] = Some(exp);
        self.exp_to_slot[exp] = Some(victim);
        self.slot_tick[victim] = self.clock;
        (victim, false)
    }

    pub fn is_resident(&self, exp: usize) -> bool {
        self.exp_to_slot.get(exp).copied().flatten().is_some()
    }
}

struct PackedExpertHost {
    slab: HostExpertSlab,
    ty: GgmlType,
    n_in: usize,
    n_out: usize,
    per_exp_bytes: usize,
}

impl PackedExpertHost {
    fn from_gguf_3d(g: &Gguf, name: &str, isq: IsqMode) -> Result<(Self, usize)> {
        let t = g.tensor(name)?;
        if t.dims.len() < 3 || t.dims[3..].iter().any(|&d| d != 1) {
            bail!("{name}: expected 3-D expert tensor, got dims {:?}", t.dims);
        }
        let n_in = t.dims[0] as usize;
        let n_out = t.dims[1] as usize;
        let n_exp = t.dims[2] as usize;
        let raw = g.tensor_bytes(t)?;
        let src_per_exp = t.ty.bytes_for((n_in * n_out) as u64);
        if raw.len() != src_per_exp * n_exp {
            bail!("{name}: byte size {} != {} * {n_exp}", raw.len(), src_per_exp);
        }

        let can_isq = isq != IsqMode::None
            && matches!(t.ty, GgmlType::F32 | GgmlType::BF16 | GgmlType::F16)
            && n_in.is_multiple_of(32);
        if can_isq {
            let eff = if isq == IsqMode::Q4K && !n_in.is_multiple_of(256) { IsqMode::Q4_0 } else { isq };
            let target_ty = match eff {
                IsqMode::Q8_0 => GgmlType::Q8_0,
                IsqMode::Q4K => GgmlType::Q4K,
                IsqMode::Q4_0 => GgmlType::Q4_0,
                IsqMode::None => unreachable!(),
            };
            let dst_per_exp = target_ty.bytes_for((n_in * n_out) as u64);
            let mut packed = Vec::with_capacity(dst_per_exp * n_exp);
            let mut row_f32 = vec![0.0f32; n_in];
            let row_src = t.ty.bytes_for(n_in as u64);
            for r in 0..(n_out * n_exp) {
                ops::dequant_gguf_row(t.ty, &raw[r * row_src..(r + 1) * row_src], &mut row_f32)?;
                match eff {
                    IsqMode::Q8_0 => ops::quantize_q8_0(&row_f32, &mut packed),
                    IsqMode::Q4K => ops::quantize_q4_k(&row_f32, &mut packed),
                    IsqMode::Q4_0 => ops::quantize_q4_0(&row_f32, &mut packed),
                    IsqMode::None => unreachable!(),
                }
            }
            let slab = HostExpertSlab::from_bytes(&packed);
            return Ok((Self { slab, ty: target_ty, n_in, n_out, per_exp_bytes: dst_per_exp }, n_exp));
        }

        if !t.ty.has_gpu_kernel() {
            bail!("{name}: GGUF type {:?} has no GPU kernel", t.ty);
        }
        let slab = HostExpertSlab::from_bytes(raw);
        Ok((Self { slab, ty: t.ty, n_in, n_out, per_exp_bytes: src_per_exp }, n_exp))
    }

    #[inline]
    fn expert_bytes(&self, exp: usize) -> &[u8] {
        self.slab.slice(exp * self.per_exp_bytes, self.per_exp_bytes)
    }
}

/// Lightweight non-timing CUDA event for GPU-only async H2D/compute slot synchronization.
struct SlotEvent {
    ev: cu::CUevent,
    ctx: Arc<CudaContext>,
}

// SAFETY: `CUevent` handles are opaque CUDA driver objects safe to send/sync across threads
// when guarded by `Mutex<TieredBankState>` and synchronized before destruction.
unsafe impl Send for SlotEvent {}
unsafe impl Sync for SlotEvent {}

impl SlotEvent {
    fn new(ctx: &Arc<CudaContext>) -> Option<Self> {
        if ctx.bind_to_thread().is_err() {
            return None;
        }
        let mut ev: cu::CUevent = std::ptr::null_mut();
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver event lifecycle
        let res = unsafe { cu::cuEventCreate(&mut ev, cu::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32) };
        if res == cu::CUresult::CUDA_SUCCESS && !ev.is_null() {
            Some(Self { ev, ctx: Arc::clone(ctx) })
        } else {
            None
        }
    }

    #[inline]
    fn record(&self, stream: &Arc<CudaStream>) -> Result<()> {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver event lifecycle
        let res = unsafe { cu::cuEventRecord(self.ev, stream.cu_stream()) };
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("expert_cache: cuEventRecord failed: {res:?}");
        }
        Ok(())
    }

    #[inline]
    fn query_ready(&self) -> Result<bool> {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver event lifecycle
        match unsafe { cu::cuEventQuery(self.ev) } {
            cu::CUresult::CUDA_SUCCESS => Ok(true),
            cu::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            other => bail!("expert_cache: cuEventQuery failed: {other:?}"),
        }
    }

    #[inline]
    fn wait_on(&self, stream: &Arc<CudaStream>) -> Result<()> {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver event lifecycle
        let res = unsafe { cu::cuStreamWaitEvent(stream.cu_stream(), self.ev, 0) };
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("expert_cache: cuStreamWaitEvent failed: {res:?}");
        }
        Ok(())
    }

    #[inline]
    fn sync(&self) -> Result<()> {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver event lifecycle
        let res = unsafe { cu::cuEventSynchronize(self.ev) };
        if res != cu::CUresult::CUDA_SUCCESS {
            bail!("expert_cache: cuEventSynchronize failed: {res:?}");
        }
        Ok(())
    }
}

impl Drop for SlotEvent {
    fn drop(&mut self) {
        if !self.ev.is_null() {
            let _ = self.ctx.bind_to_thread();
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver event lifecycle
            unsafe {
                let _ = cu::cuEventDestroy_v2(self.ev);
            }
            self.ev = std::ptr::null_mut();
        }
    }
}

/// Count how many cache slots currently hold an expert present in `active_experts`.
#[inline]
fn count_resident_in_batch(slot_to_exp: &[Option<usize>], active_experts: &[usize]) -> usize {
    slot_to_exp.iter().flatten().filter(|e| active_experts.contains(e)).count()
}

/// Single-expert VRAM staging buffer for double-buffered `fetch_scratch` transfers,
/// allowing H2D writes to complete off the live slot before an O(1) handle swap (`swap_from_scratch`).
struct FetchScratchBank {
    gate: Option<QuantWeight>,
    up: QuantWeight,
    down: QuantWeight,
    h2d_event: Option<SlotEvent>,
    h2d_inflight: bool,
    staged_exp: Option<usize>,
}

struct TieredBankState {
    ctx: Arc<CudaContext>,
    lru: LruSlotTable,
    prefetch_stream: Arc<CudaStream>,
    gate_host: Option<PackedExpertHost>,
    up_host: PackedExpertHost,
    down_host: PackedExpertHost,
    gate_slots: Vec<QuantWeight>,
    up_slots: Vec<QuantWeight>,
    down_slots: Vec<QuantWeight>,
    /// Per-slot event recorded on `prefetch_stream` after that slot's H2D copies are queued.
    h2d_events: Vec<Option<SlotEvent>>,
    /// True while `h2d_events[slot]` may still be uncompleted on `prefetch_stream`.
    h2d_inflight: Vec<bool>,
    /// Per-slot event recorded on the compute stream after kernels reading that slot are launched.
    use_events: Vec<Option<SlotEvent>>,
    /// True while `use_events[slot]` may still be uncompleted on the compute stream.
    use_inflight: Vec<bool>,
    /// Lazily allocated double-buffered off-slot H2D scratch banks.
    fetch_scratch: [Option<FetchScratchBank>; 2],
}

impl TieredBankState {
    /// Queue H2D transfers for `exp` into `slot` on `prefetch_stream` without stalling the host
    /// in the common case:
    /// - If `slot` has an uncompleted H2D event, polls `cuEventQuery` and waits only on that
    ///   specific slot's event if it is still in flight (never re-recording an active event).
    /// - If `slot` has an uncompleted compute-read event, polls `cuEventQuery` and inserts a
    ///   GPU-only `cuStreamWaitEvent(prefetch_stream, use_ev)` if still active (preventing WAR
    ///   overwrite with zero host stall).
    /// - Records `h2d_events[slot]` on `prefetch_stream` instead of calling `synchronize()`.
    fn stage_slot(&mut self, slot: usize, exp: usize) -> Result<()> {
        if self.h2d_inflight[slot] {
            if let Some(ev) = &self.h2d_events[slot] {
                if !ev.query_ready()? {
                    ev.sync()?;
                }
            } else {
                self.prefetch_stream.synchronize()?;
            }
            self.h2d_inflight[slot] = false;
        }
        if self.use_inflight[slot] {
            if let Some(use_ev) = &self.use_events[slot] {
                if use_ev.query_ready()? {
                    self.use_inflight[slot] = false;
                } else {
                    use_ev.wait_on(&self.prefetch_stream)?;
                }
            } else {
                self.use_inflight[slot] = false;
            }
        }
        if let Some(gh) = self.gate_host.as_ref() {
            self.prefetch_stream.memcpy_htod(gh.expert_bytes(exp), &mut self.gate_slots[slot].bytes)?;
        }
        self.prefetch_stream.memcpy_htod(self.up_host.expert_bytes(exp), &mut self.up_slots[slot].bytes)?;
        self.prefetch_stream.memcpy_htod(self.down_host.expert_bytes(exp), &mut self.down_slots[slot].bytes)?;
        if let Some(ev) = &self.h2d_events[slot] {
            ev.record(&self.prefetch_stream)?;
            self.h2d_inflight[slot] = true;
        } else {
            self.prefetch_stream.synchronize()?;
            self.h2d_inflight[slot] = false;
        }
        Ok(())
    }

    fn alloc_scratch_bank(&self) -> Result<FetchScratchBank> {
        let gate = if let Some(gh) = &self.gate_host {
            Some(QuantWeight {
                bytes: self.prefetch_stream.alloc_zeros::<u8>(gh.per_exp_bytes)?,
                ty: gh.ty,
                n_in: gh.n_in,
                n_out: gh.n_out,
                out_scale: 1.0,
                w4: None,
                w8: None,
                cu8: None,
                i8tc: None,
            })
        } else {
            None
        };
        let up = QuantWeight {
            bytes: self.prefetch_stream.alloc_zeros::<u8>(self.up_host.per_exp_bytes)?,
            ty: self.up_host.ty,
            n_in: self.up_host.n_in,
            n_out: self.up_host.n_out,
            out_scale: 1.0,
            w4: None,
            w8: None,
            cu8: None,
            i8tc: None,
        };
        let down = QuantWeight {
            bytes: self.prefetch_stream.alloc_zeros::<u8>(self.down_host.per_exp_bytes)?,
            ty: self.down_host.ty,
            n_in: self.down_host.n_in,
            n_out: self.down_host.n_out,
            out_scale: 1.0,
            w4: None,
            w8: None,
            cu8: None,
            i8tc: None,
        };
        Ok(FetchScratchBank {
            gate,
            up,
            down,
            h2d_event: SlotEvent::new(&self.ctx),
            h2d_inflight: false,
            staged_exp: None,
        })
    }

    fn stage_to_scratch(&mut self, exp: usize, bank_idx: usize) -> Result<()> {
        let idx = bank_idx & 1;
        if self.fetch_scratch[idx].is_none() {
            let bank = self.alloc_scratch_bank()?;
            self.fetch_scratch[idx] = Some(bank);
        }
        let bank = self.fetch_scratch[idx].as_mut().expect("scratch bank initialized");
        if bank.h2d_inflight {
            if let Some(ev) = &bank.h2d_event {
                if !ev.query_ready()? {
                    ev.sync()?;
                }
            } else {
                self.prefetch_stream.synchronize()?;
            }
            bank.h2d_inflight = false;
        }
        if let (Some(gh), Some(gb)) = (self.gate_host.as_ref(), bank.gate.as_mut()) {
            self.prefetch_stream.memcpy_htod(gh.expert_bytes(exp), &mut gb.bytes)?;
        }
        self.prefetch_stream.memcpy_htod(self.up_host.expert_bytes(exp), &mut bank.up.bytes)?;
        self.prefetch_stream.memcpy_htod(self.down_host.expert_bytes(exp), &mut bank.down.bytes)?;
        if let Some(ev) = &bank.h2d_event {
            ev.record(&self.prefetch_stream)?;
            bank.h2d_inflight = true;
        } else {
            self.prefetch_stream.synchronize()?;
            bank.h2d_inflight = false;
        }
        bank.staged_exp = Some(exp);
        Ok(())
    }

    fn swap_from_scratch(&mut self, slot: usize, exp: usize, bank_idx: usize) -> Result<()> {
        let idx = bank_idx & 1;
        if slot >= self.lru.slot_to_exp.len() {
            bail!("expert_cache: swap_from_scratch slot {slot} out of bounds ({})", self.lru.slot_to_exp.len());
        }
        if exp >= self.lru.exp_to_slot.len() {
            bail!("expert_cache: swap_from_scratch exp {exp} out of bounds ({})", self.lru.exp_to_slot.len());
        }
        let Some(bank) = self.fetch_scratch[idx].as_mut() else {
            bail!("expert_cache: swap_from_scratch bank {idx} not staged");
        };
        if bank.staged_exp != Some(exp) {
            bail!("expert_cache: swap_from_scratch bank {idx} holds {:?}, expected Some({exp})", bank.staged_exp);
        }
        if self.use_inflight[slot] {
            if let Some(use_ev) = &self.use_events[slot] {
                if !use_ev.query_ready()? {
                    use_ev.sync()?;
                }
            }
            self.use_inflight[slot] = false;
        }
        if let (Some(gs), Some(gb)) = (self.gate_slots.get_mut(slot), bank.gate.as_mut()) {
            std::mem::swap(gs, gb);
        }
        std::mem::swap(&mut self.up_slots[slot], &mut bank.up);
        std::mem::swap(&mut self.down_slots[slot], &mut bank.down);
        std::mem::swap(&mut self.h2d_events[slot], &mut bank.h2d_event);
        std::mem::swap(&mut self.h2d_inflight[slot], &mut bank.h2d_inflight);
        bank.staged_exp = None;

        if let Some(prev_slot) = self.lru.exp_to_slot[exp] {
            if prev_slot != slot {
                self.lru.slot_to_exp[prev_slot] = None;
            }
        }
        if let Some(old_exp) = self.lru.slot_to_exp[slot] {
            self.lru.exp_to_slot[old_exp] = None;
        }
        self.lru.clock += 1;
        self.lru.slot_to_exp[slot] = Some(exp);
        self.lru.exp_to_slot[exp] = Some(slot);
        self.lru.slot_tick[slot] = self.lru.clock;
        Ok(())
    }

    /// Ensure `compute_stream` observes any in-flight H2D into `slot` via GPU-only
    /// `cuStreamWaitEvent` (zero host stall; skips wait if `cuEventQuery` reports complete).
    #[inline]
    fn wait_slot_ready(&mut self, slot: usize, compute_stream: &Arc<CudaStream>) -> Result<()> {
        if !self.h2d_inflight[slot] {
            return Ok(());
        }
        if let Some(ev) = &self.h2d_events[slot] {
            if ev.query_ready()? {
                self.h2d_inflight[slot] = false;
            } else {
                ev.wait_on(compute_stream)?;
            }
        } else {
            self.prefetch_stream.synchronize()?;
            self.h2d_inflight[slot] = false;
        }
        Ok(())
    }
}

impl Drop for TieredBankState {
    fn drop(&mut self) {
        // Drain any in-flight async H2D DMAs and compute reads before freeing pinned host slabs,
        // VRAM slot buffers, or CUDA events.
        let _ = self.prefetch_stream.synchronize();
        for (ev_opt, inflight) in self.use_events.iter().zip(self.use_inflight.iter()) {
            if *inflight {
                if let Some(ev) = ev_opt {
                    let _ = ev.sync();
                }
            }
        }
    }
}

/// Device-resident OR Strata-style VRAM + Pinned-Host tiered MoE expert bank for one layer.
pub struct ExpertBank(ExpertBankInner);

enum ExpertBankInner {
    Resident { gate: Option<Vec<QuantWeight>>, up: Vec<QuantWeight>, down: Vec<QuantWeight> },
    Tiered(Box<Mutex<TieredBankState>>),
}

impl ExpertBank {
    /// Load a layer's routed experts (`ffn_gate_exps` optional for non-gated SqReLU MoEs like NemoChonk,
    /// `ffn_up_exps`, `ffn_down_exps`). If `hot_slots >= n_experts`, uploads all experts to VRAM;
    /// otherwise allocates `hot_slots` VRAM cache slots and pins all experts in host RAM.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        g: &Gguf,
        gate_name: Option<&str>,
        up_name: &str,
        down_name: &str,
        isq: IsqMode,
        hot_slots: Option<usize>,
        min_active_slots: usize,
    ) -> Result<Self> {
        let up_t = g.tensor(up_name)?;
        let n_exp = up_t.dims.get(2).copied().unwrap_or(0) as usize;
        let slots = hot_slots.unwrap_or(n_exp).clamp(min_active_slots.max(2), n_exp.max(2));

        if slots >= n_exp {
            let gate = gate_name.map(|n| QuantWeight::load_3d_experts(g, stream, n, isq)).transpose()?;
            let up = QuantWeight::load_3d_experts(g, stream, up_name, isq)?;
            let down = QuantWeight::load_3d_experts(g, stream, down_name, isq)?;
            return Ok(Self(ExpertBankInner::Resident { gate, up, down }));
        }

        let gate_host = gate_name.map(|n| PackedExpertHost::from_gguf_3d(g, n, isq).map(|x| x.0)).transpose()?;
        let (up_host, _) = PackedExpertHost::from_gguf_3d(g, up_name, isq)?;
        let (down_host, _) = PackedExpertHost::from_gguf_3d(g, down_name, isq)?;

        let prefetch_stream = ctx.new_stream()?;
        let mut lru = LruSlotTable::new(n_exp, slots);
        let mut gate_slots = Vec::with_capacity(if gate_host.is_some() { slots } else { 0 });
        let mut up_slots = Vec::with_capacity(slots);
        let mut down_slots = Vec::with_capacity(slots);

        // Warm-populate initial `0..slots` experts into VRAM so cold start already has hot slots!
        for s_idx in 0..slots {
            let _ = lru.acquire(s_idx, &[]);
            if let Some(gh) = &gate_host {
                gate_slots.push(QuantWeight {
                    bytes: stream.clone_htod(gh.expert_bytes(s_idx))?,
                    ty: gh.ty,
                    n_in: gh.n_in,
                    n_out: gh.n_out,
                    out_scale: 1.0,
                    w4: None,
                    w8: None,
                    cu8: None,
                    i8tc: None,
                });
            }
            up_slots.push(QuantWeight {
                bytes: stream.clone_htod(up_host.expert_bytes(s_idx))?,
                ty: up_host.ty,
                n_in: up_host.n_in,
                n_out: up_host.n_out,
                out_scale: 1.0,
                w4: None,
                w8: None,
                cu8: None,
                i8tc: None,
            });
            down_slots.push(QuantWeight {
                bytes: stream.clone_htod(down_host.expert_bytes(s_idx))?,
                ty: down_host.ty,
                n_in: down_host.n_in,
                n_out: down_host.n_out,
                out_scale: 1.0,
                w4: None,
                w8: None,
                cu8: None,
                i8tc: None,
            });
        }
        // Reset hit/miss counters after warmup.
        lru.hits = 0;
        lru.misses = 0;

        let h2d_events = (0..slots).map(|_| SlotEvent::new(ctx)).collect();
        let use_events = (0..slots).map(|_| SlotEvent::new(ctx)).collect();

        Ok(Self(ExpertBankInner::Tiered(Box::new(Mutex::new(TieredBankState {
            ctx: Arc::clone(ctx),
            lru,
            prefetch_stream,
            gate_host,
            up_host,
            down_host,
            gate_slots,
            up_slots,
            down_slots,
            h2d_events,
            h2d_inflight: vec![false; slots],
            use_events,
            use_inflight: vec![false; slots],
            fetch_scratch: [None, None],
        })))))
    }

    /// Asynchronously prefetch `active_experts` onto the GPU over the dedicated H2D DMA stream
    /// ahead of expert compute, hiding PCIe transfer latency behind earlier GPU work.
    ///
    /// Never stalls the host on `prefetch_stream.synchronize()`: each staged slot records a
    /// non-timing `CUevent` waited on the compute stream via `cuStreamWaitEvent` only when that
    /// slot is actually consumed in [`Self::forward_expert`].
    pub fn prefetch(&self, active_experts: &[usize]) -> Result<()> {
        let ExpertBankInner::Tiered(mtx) = &self.0 else {
            return Ok(());
        };
        let mut st = mtx.lock().unwrap();
        let n_slots = st.lru.slot_to_exp.len();
        let mut resident_in_batch = count_resident_in_batch(&st.lru.slot_to_exp, active_experts);
        for &exp in active_experts {
            if st.lru.is_resident(exp) {
                continue;
            }
            // Avoid evicting an expert that this same prefetch batch already placed into a slot.
            if resident_in_batch >= n_slots {
                break;
            }
            let (slot, _) = st.lru.acquire(exp, active_experts);
            st.stage_slot(slot, exp)?;
            resident_in_batch += 1;
        }
        Ok(())
    }

    /// Run one routed expert's forward pass `down(act(gate(x)) * up(x))` (or `down(act(up(x)))`
    /// when `gate` is `None`), streaming from pinned host RAM on an LRU miss.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_expert(
        &self,
        exp: usize,
        pinned_step: &[usize],
        k: &Kernels,
        x: &CudaSlice<f32>,
        inter_buf: &mut CudaSlice<f32>,
        up_buf: &mut CudaSlice<f32>,
        out_buf: &mut CudaSlice<f32>,
        m: u32,
        act_kind: u32, // 0 = silu, 1 = gelu_tanh, 2 = sqrelu
        sqrelu_clamp: f32,
    ) -> Result<()> {
        let mut exec = |gw: Option<&QuantWeight>, uw: &QuantWeight, dw: &QuantWeight| -> Result<()> {
            let n_in = uw.n_in as u32;
            let n_ff = uw.n_out as u32;
            match gw {
                Some(g_weight) => {
                    if m == 1 && sqrelu_clamp == 0.0 {
                        k.ffn_gate_up_gguf(
                            inter_buf,
                            &g_weight.bytes,
                            g_weight.ty,
                            &uw.bytes,
                            uw.ty,
                            x,
                            n_in,
                            n_ff,
                            act_kind,
                        )?;
                    } else {
                        g_weight.matmul(k, inter_buf, x, None, m)?;
                        uw.matmul(k, up_buf, x, None, m)?;
                        match act_kind {
                            1 => k.gelu_tanh_inplace(inter_buf, m * n_ff)?,
                            2 => k.sqrelu_inplace(inter_buf, sqrelu_clamp, m * n_ff)?,
                            _ => k.silu_inplace(inter_buf, m * n_ff)?,
                        }
                        k.mul_assign(inter_buf, up_buf, m * n_ff)?;
                    }
                }
                None => {
                    uw.matmul(k, inter_buf, x, None, m)?;
                    match act_kind {
                        1 => k.gelu_tanh_inplace(inter_buf, m * n_ff)?,
                        2 => k.sqrelu_inplace(inter_buf, sqrelu_clamp, m * n_ff)?,
                        _ => k.silu_inplace(inter_buf, m * n_ff)?,
                    }
                }
            }
            dw.matmul(k, out_buf, inter_buf, None, m)
        };

        match &self.0 {
            ExpertBankInner::Resident { gate, up, down } => exec(gate.as_ref().map(|g| &g[exp]), &up[exp], &down[exp]),
            ExpertBankInner::Tiered(mtx) => {
                let mut st = mtx.lock().unwrap();
                let (slot, hit) = st.lru.acquire(exp, pinned_step);
                if !hit {
                    st.stage_slot(slot, exp)?;
                }
                let compute_stream = k.stream();
                st.wait_slot_ready(slot, compute_stream)?;
                let gw = st.gate_host.is_some().then(|| &st.gate_slots[slot]);
                let res = exec(gw, &st.up_slots[slot], &st.down_slots[slot]);
                if let Some(use_ev) = &st.use_events[slot] {
                    let rec = use_ev.record(compute_stream);
                    if rec.is_ok() {
                        st.use_inflight[slot] = true;
                    }
                    res?;
                    rec
                } else {
                    res
                }
            }
        }
    }

    pub fn expert_ff_dim(&self) -> usize {
        match &self.0 {
            ExpertBankInner::Resident { up, .. } => up.first().map_or(0, |w| w.n_out),
            ExpertBankInner::Tiered(mtx) => mtx.lock().unwrap().up_host.n_out,
        }
    }

    /// Stage expert `exp` asynchronously into double-buffered off-slot scratch bank `bank_idx` (`0` or `1`).
    /// No-op for resident banks; scratch VRAM is allocated lazily on first call.
    pub fn stage_to_scratch(&self, exp: usize, bank_idx: usize) -> Result<()> {
        let ExpertBankInner::Tiered(mtx) = &self.0 else {
            return Ok(());
        };
        mtx.lock().unwrap().stage_to_scratch(exp, bank_idx)
    }

    /// Swap a previously staged double-buffered scratch bank (`bank_idx`) into live cache `slot`
    /// in O(1) without a device-to-device copy, transferring its in-flight `CUevent` sync state.
    pub fn swap_from_scratch(&self, slot: usize, exp: usize, bank_idx: usize) -> Result<()> {
        let ExpertBankInner::Tiered(mtx) = &self.0 else {
            return Ok(());
        };
        mtx.lock().unwrap().swap_from_scratch(slot, exp, bank_idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_slot_table_hits_evicts_and_respects_active_set() {
        let mut lru = LruSlotTable::new(8, 3);
        assert_eq!(lru.acquire(0, &[0, 1]), (0, false));
        assert_eq!(lru.acquire(1, &[0, 1]), (1, false));
        assert_eq!(lru.acquire(2, &[0, 1, 2]), (2, false));
        // Repeat access to 0 refreshes its timestamp -> slot 1 becomes oldest.
        assert_eq!(lru.acquire(0, &[0]), (0, true));
        // Requesting expert 5 while [0, 1] are pinned in the current step must evict slot 2!
        let (slot, hit) = lru.acquire(5, &[0, 1, 5]);
        assert!(!hit);
        assert_eq!(slot, 2);
        assert!(lru.is_resident(0));
        assert!(lru.is_resident(1));
        assert!(lru.is_resident(5));
        assert!(!lru.is_resident(2));
        assert_eq!(lru.hits, 1);
        assert_eq!(lru.misses, 4);
    }

    #[test]
    fn prefetch_batch_count_prevents_self_eviction() {
        let mut lru = LruSlotTable::new(8, 3);
        let batch = [2, 3, 4, 5, 6];
        // Empty cache has 0 experts from `batch`.
        assert_eq!(count_resident_in_batch(&lru.slot_to_exp, &batch), 0);
        // Simulate prefetch loop capping at `n_slots`.
        let n_slots = lru.slot_to_exp.len();
        let mut resident_in_batch = count_resident_in_batch(&lru.slot_to_exp, &batch);
        for &exp in &batch {
            if lru.is_resident(exp) {
                continue;
            }
            if resident_in_batch >= n_slots {
                break;
            }
            let _ = lru.acquire(exp, &batch);
            resident_in_batch += 1;
        }
        assert_eq!(count_resident_in_batch(&lru.slot_to_exp, &batch), 3);
        assert!(lru.is_resident(2));
        assert!(lru.is_resident(3));
        assert!(lru.is_resident(4));
        assert!(!lru.is_resident(5));
        assert!(!lru.is_resident(6));
        assert_eq!(lru.misses, 3);
    }
}
