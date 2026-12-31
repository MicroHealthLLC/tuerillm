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

/// Page-locked (pinned) or fallback heap host buffer holding `n_experts * bytes_per_expert` bytes.
struct HostExpertSlab {
    ptr: *mut u8,
    len: usize,
    pinned: bool,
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
            return Self { ptr: std::ptr::null_mut(), len: 0, pinned: false, fallback: Vec::new() };
        }
        if crate::driver_present() {
            let mut raw_ptr: *mut c_void = std::ptr::null_mut();
            // CU_MEMHOSTALLOC_PORTABLE = 0x01 so any CUDA context/stream can DMA from it at full PCIe BW.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host memory alloc/free or bounds-checked slice access
            let res = unsafe { cu::cuMemHostAlloc(&mut raw_ptr, len, cu::CU_MEMHOSTALLOC_PORTABLE) };
            if res == cu::CUresult::CUDA_SUCCESS && !raw_ptr.is_null() {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host memory alloc/free or bounds-checked slice access
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), raw_ptr as *mut u8, len);
                }
                return Self { ptr: raw_ptr as *mut u8, len, pinned: true, fallback: Vec::new() };
            }
        }
        let mut fallback = src.to_vec();
        let ptr = fallback.as_mut_ptr();
        Self { ptr, len, pinned: false, fallback }
    }

    #[inline]
    fn slice(&self, offset: usize, size: usize) -> &[u8] {
        assert!(offset + size <= self.len);
        if self.pinned {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host memory alloc/free or bounds-checked slice access
            unsafe { std::slice::from_raw_parts(self.ptr.add(offset), size) }
        } else {
            &self.fallback[offset..offset + size]
        }
    }
}

impl Drop for HostExpertSlab {
    fn drop(&mut self) {
        if self.pinned && !self.ptr.is_null() {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host memory alloc/free or bounds-checked slice access
            unsafe {
                let _ = cu::cuMemFreeHost(self.ptr as *mut c_void);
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

struct TieredBankState {
    lru: LruSlotTable,
    prefetch_stream: Arc<CudaStream>,
    gate_host: Option<PackedExpertHost>,
    up_host: PackedExpertHost,
    down_host: PackedExpertHost,
    gate_slots: Vec<QuantWeight>,
    up_slots: Vec<QuantWeight>,
    down_slots: Vec<QuantWeight>,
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

        Ok(Self(ExpertBankInner::Tiered(Box::new(Mutex::new(TieredBankState {
            lru,
            prefetch_stream,
            gate_host,
            up_host,
            down_host,
            gate_slots,
            up_slots,
            down_slots,
        })))))
    }

    /// Asynchronously prefetch `active_experts` onto the GPU over the dedicated H2D DMA stream
    /// ahead of expert compute, hiding PCIe transfer latency behind earlier GPU work.
    pub fn prefetch(&self, active_experts: &[usize]) -> Result<()> {
        let ExpertBankInner::Tiered(mtx) = &self.0 else {
            return Ok(());
        };
        let mut st = mtx.lock().unwrap();
        let TieredBankState { lru, prefetch_stream, gate_host, up_host, down_host, gate_slots, up_slots, down_slots } =
            &mut *st;
        let mut any_dma = false;
        for &exp in active_experts {
            if lru.is_resident(exp) {
                continue;
            }
            let (slot, _) = lru.acquire(exp, active_experts);
            if let Some(gh) = gate_host.as_ref() {
                prefetch_stream.memcpy_htod(gh.expert_bytes(exp), &mut gate_slots[slot].bytes)?;
            }
            prefetch_stream.memcpy_htod(up_host.expert_bytes(exp), &mut up_slots[slot].bytes)?;
            prefetch_stream.memcpy_htod(down_host.expert_bytes(exp), &mut down_slots[slot].bytes)?;
            any_dma = true;
        }
        if any_dma {
            prefetch_stream.synchronize()?;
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
                let TieredBankState {
                    lru,
                    prefetch_stream,
                    gate_host,
                    up_host,
                    down_host,
                    gate_slots,
                    up_slots,
                    down_slots,
                } = &mut *st;
                let (slot, hit) = lru.acquire(exp, pinned_step);
                if !hit {
                    if let Some(gh) = gate_host.as_ref() {
                        prefetch_stream.memcpy_htod(gh.expert_bytes(exp), &mut gate_slots[slot].bytes)?;
                    }
                    prefetch_stream.memcpy_htod(up_host.expert_bytes(exp), &mut up_slots[slot].bytes)?;
                    prefetch_stream.memcpy_htod(down_host.expert_bytes(exp), &mut down_slots[slot].bytes)?;
                    prefetch_stream.synchronize()?;
                }
                let gw = gate_host.is_some().then(|| &gate_slots[slot]);
                exec(gw, &up_slots[slot], &down_slots[slot])
            }
        }
    }

    pub fn expert_ff_dim(&self) -> usize {
        match &self.0 {
            ExpertBankInner::Resident { up, .. } => up.first().map_or(0, |w| w.n_out),
            ExpertBankInner::Tiered(mtx) => mtx.lock().unwrap().up_host.n_out,
        }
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
}
