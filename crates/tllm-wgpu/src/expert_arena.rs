//! VRAM expert arenas of split MoE layers: slot policy, next-layer prediction and read-ahead.
//!
//! A split layer (routed experts that do not all fit VRAM) keeps `slots` experts resident per
//! layer. Which expert sits in which slot follows use (Strata `ExpertStream`, LocalMaxxer
//! `gmodel.rs` `maintain`/`trade`):
//!
//! * **Slot policy.** Every expert has a decayed use count (`0.995^tokens`, LocalMaxxer
//!   `gmodel.rs:2369`). A routed expert that is not resident takes the slot of the lowest-count
//!   expert this step does not use, but only when its count beats the victim's by a margin
//!   (`victim * 1.5 + 0.5`, hysteresis from `gmodel.rs:2395-2425`); otherwise it runs on the CPU.
//! * **Prediction + read-ahead** (Strata `ExpertStream::ahead()`, `stream.cpp:917-960`). While
//!   layer `l`'s segment is read back, layer `l + 1`'s router has already been applied to layer
//!   `l`'s FFN input on the GPU. Its top experts get `madvise(WILLNEED)` read-ahead and, when
//!   they beat the slot policy, a VRAM copy before the layer's own routing arrives. Hits are
//!   counted in [`ExpertArenaStats`].

use anyhow::{Context, Result};

use crate::backend::WgpuAccel;
use crate::cpu::CpuGgufBackend;

/// Per-token decay of the expert use counts (LocalMaxxer `gmodel.rs:2369`).
pub(crate) const DECAY: f32 = 0.995;
/// A newcomer needs `count > victim * HYST + MARGIN` to take a slot.
const HYST: f32 = 1.5;
const MARGIN: f32 = 0.5;
/// A predicted expert counts as this many uses when competing for a slot.
const SPEC_CREDIT: f32 = 1.0;
/// Prediction runs for decode-sized steps only: a prefill chunk touches nearly every expert.
pub(crate) const PRED_ROWS: usize = 4;

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// Experts to predict per row for a layer with `top_k` picks (`TLLM_EXPERT_PREFETCH`, `0` turns
/// prediction off; default 1.5 x top_k like Strata's `pre_k` 6-10 for top-8 models).
pub(crate) fn pred_k(top_k: usize, n_experts: usize) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let v = ENV.get_or_init(|| env_usize("TLLM_EXPERT_PREFETCH")).unwrap_or(top_k + top_k / 2);
    if v == 0 {
        return 0;
    }
    v.clamp(top_k, 2 * top_k).min(n_experts)
}

/// Most speculative VRAM copies per predicted layer (`TLLM_EXPERT_PREFETCH_LOADS`, Strata `pre_max`).
fn pred_loads_max() -> usize {
    static ENV: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| env_usize("TLLM_EXPERT_PREFETCH_LOADS").unwrap_or(4))
}

/// The VRAM expert arena of one split MoE layer: the layer's banks hold `slots` experts.
pub(crate) struct ExpertSlots {
    /// Expert id -> slot (`u32::MAX` when not resident).
    slot_of: Vec<u32>,
    /// Slot -> expert id.
    owner: Vec<u32>,
    /// Slot -> last step that used it.
    last_use: Vec<u64>,
    /// Expert -> decayed number of uses.
    counts: Vec<f32>,
    /// Experts the previous layer's step predicted for this layer's next routing.
    predicted: Vec<bool>,
    /// Experts copied in ahead of their routing and not used yet.
    spec: Vec<bool>,
}

impl ExpertSlots {
    /// Slots `0..hot` start out holding experts `0..hot` (what the loader uploaded).
    pub(crate) fn new(n_experts: usize, hot: usize) -> Self {
        let mut slot_of = vec![u32::MAX; n_experts];
        for (e, s) in slot_of.iter_mut().enumerate().take(hot) {
            *s = e as u32;
        }
        Self {
            slot_of,
            owner: (0..hot as u32).collect(),
            last_use: vec![0; hot],
            counts: vec![0.0; n_experts],
            predicted: vec![false; n_experts],
            spec: vec![false; n_experts],
        }
    }

    pub(crate) fn is_resident(&self, e: usize) -> bool {
        self.slot_of.get(e).is_some_and(|&s| s != u32::MAX)
    }

    /// Lowest-count slot among those `ok` allows (ties: least recently used).
    fn victim(&self, ok: impl Fn(usize) -> bool) -> Option<usize> {
        (0..self.owner.len()).filter(|&s| ok(s)).min_by(|&a, &b| {
            let (ca, cb) = (self.counts[self.owner[a] as usize], self.counts[self.owner[b] as usize]);
            ca.total_cmp(&cb).then(self.last_use[a].cmp(&self.last_use[b]))
        })
    }

    fn assign(&mut self, e: usize, slot: usize, tick: u64) {
        self.slot_of[self.owner[slot] as usize] = u32::MAX;
        self.owner[slot] = e as u32;
        self.slot_of[e] = slot as u32;
        self.last_use[slot] = tick;
    }

    /// Settle the prediction made for this step against what the router really picked.
    /// `needed` are the distinct routed experts; returns `(hits, spec_hits)`.
    pub(crate) fn consume_prediction(&mut self, needed: &[usize]) -> (u64, u64) {
        let (mut hits, mut spec_hits) = (0, 0);
        for &e in needed {
            hits += u64::from(self.predicted[e]);
            spec_hits += u64::from(self.spec[e] && self.is_resident(e));
        }
        self.predicted.fill(false);
        self.spec.fill(false);
        (hits, spec_hits)
    }

    /// Plan one step: `picks` are the experts the router chose (with repeats, one per token and
    /// top-k position) for `n_tokens` tokens. Returns the experts to copy in as `(expert, slot)`;
    /// afterwards every needed expert that got a slot maps through `slot_of`, the rest is left to
    /// the CPU.
    pub(crate) fn plan(&mut self, picks: &[usize], n_tokens: usize, tick: u64) -> Vec<(usize, usize)> {
        let decay = DECAY.powi(n_tokens.min(i32::MAX as usize) as i32);
        for c in &mut self.counts {
            *c *= decay;
        }
        let mut needed: Vec<usize> = picks.iter().copied().filter(|&e| e < self.counts.len()).collect();
        for &e in &needed {
            self.counts[e] += 1.0;
        }
        needed.sort_unstable();
        needed.dedup();
        for &e in &needed {
            if self.slot_of[e] != u32::MAX {
                self.last_use[self.slot_of[e] as usize] = tick;
            }
        }
        let mut missing: Vec<usize> = needed.into_iter().filter(|&e| self.slot_of[e] == u32::MAX).collect();
        missing.sort_by(|&a, &b| self.counts[b].total_cmp(&self.counts[a]).then(a.cmp(&b)));
        let mut loads = Vec::new();
        for e in missing {
            let Some(v) = self.victim(|s| self.last_use[s] < tick) else { break };
            if self.counts[e] <= self.counts[self.owner[v] as usize] * HYST + MARGIN {
                continue;
            }
            self.assign(e, v, tick);
            loads.push((e, v));
        }
        loads
    }

    /// Mark `predicted` (distinct, best first) as expected for this layer's next routing and
    /// choose up to `max_loads` of the non-resident ones to copy in early. Slots used at `tick`
    /// and slots holding other predicted experts are never taken. Returns `(expert, slot)`.
    pub(crate) fn plan_ahead(&mut self, predicted: &[usize], max_loads: usize, tick: u64) -> Vec<(usize, usize)> {
        self.predicted.fill(false);
        self.spec.fill(false);
        for &e in predicted {
            self.predicted[e] = true;
        }
        let mut loads = Vec::new();
        for &e in predicted {
            if loads.len() >= max_loads {
                break;
            }
            if self.slot_of[e] != u32::MAX {
                continue;
            }
            let Some(v) = self.victim(|s| self.last_use[s] < tick && !self.predicted[self.owner[s] as usize]) else {
                break;
            };
            if self.counts[e] + SPEC_CREDIT <= self.counts[self.owner[v] as usize] * HYST {
                continue;
            }
            self.assign(e, v, tick);
            self.spec[e] = true;
            loads.push((e, v));
        }
        loads
    }
}

/// Expert arenas of every split MoE layer, plus hit counters for the engine report.
#[derive(Default)]
pub(crate) struct MoeCache {
    layers: Vec<Option<ExpertSlots>>,
    tick: u64,
    pub(crate) stats: ExpertArenaStats,
}

/// Routed expert uses on split layers: already in VRAM, copied into VRAM, or run on the CPU; plus
/// how well the next-layer prediction did and how many host turns overlapped the GPU.
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct ExpertArenaStats {
    pub(crate) hits: u64,
    pub(crate) loads: u64,
    pub(crate) cpu: u64,
    pub(crate) bytes_loaded: u64,
    /// Distinct routed experts on layers that had a prediction made for them.
    pub(crate) pred_needed: u64,
    /// Of those, experts the previous layer's step had predicted.
    pub(crate) pred_hits: u64,
    /// Experts copied into VRAM ahead of their routing.
    pub(crate) pred_loads: u64,
    /// Early copies that the routing then used.
    pub(crate) pred_load_hits: u64,
    /// Experts whose disk read-ahead was started from a prediction.
    pub(crate) pred_prefetch: u64,
    /// Split layers whose resident-expert work was submitted before the CPU computed the rest.
    pub(crate) overlapped: u64,
}

impl MoeCache {
    /// One arena per layer that splits: `Some((n_experts, hot))`.
    pub(crate) fn new(layers: impl Iterator<Item = Option<(usize, usize)>>) -> Self {
        Self { layers: layers.map(|l| l.map(|(n, hot)| ExpertSlots::new(n, hot))).collect(), ..Default::default() }
    }

    pub(crate) fn count_overlap(&mut self) {
        self.stats.overlapped += 1;
    }
}

/// Map one split layer's routing onto its VRAM arena: copy routed experts that are not resident
/// into slots the policy frees, rewrite `route` (`[expert u32, weight f32]` per slot) to slot
/// indices, and return the assignments `(token, expert, weight)` left for the CPU (those are
/// masked in `route`: weight 0, slot 0).
#[allow(clippy::too_many_arguments)]
pub(crate) fn arena_route(
    cache: &std::sync::Mutex<MoeCache>,
    il: usize,
    hot: usize,
    route: &mut [u32],
    top_k: usize,
    banks: &[&String],
    inner: &CpuGgufBackend,
    accel: &WgpuAccel,
) -> Result<Vec<(usize, usize, f32)>> {
    let n_slots = route.len() / 2;
    let mut mc = cache.lock().unwrap_or_else(|p| p.into_inner());
    mc.tick += 1;
    let tick = mc.tick;
    let MoeCache { layers, stats, .. } = &mut *mc;
    let arena = layers.get_mut(il).and_then(Option::as_mut).context("split MoE layer without an expert arena")?;
    let picks: Vec<usize> = (0..n_slots).map(|k| route[k * 2] as usize).collect();
    let mut needed = picks.clone();
    needed.sort_unstable();
    needed.dedup();
    needed.retain(|&e| e < arena.slot_of.len());
    let resident_before: std::collections::HashSet<usize> =
        needed.iter().copied().filter(|&e| arena.is_resident(e)).collect();
    let (pred_hits, pred_load_hits) = arena.consume_prediction(&needed);
    if n_slots / top_k.max(1) <= PRED_ROWS {
        stats.pred_needed += needed.len() as u64;
        stats.pred_hits += pred_hits;
        stats.pred_load_hits += pred_load_hits;
    }
    if hot > 0 {
        let loads = arena.plan(&picks, n_slots / top_k.max(1), tick);
        // Start every disk read first so they overlap, then copy.
        for &(e, _) in &loads {
            for name in banks {
                prefetch_expert(inner, accel, name, e);
            }
        }
        for (e, slot) in loads {
            for name in banks {
                stats.bytes_loaded += load_expert_slot(inner, accel, name, e, slot)?;
            }
        }
    }
    let mut cold = Vec::new();
    for k in 0..n_slots {
        let e = route[k * 2] as usize;
        match arena.slot_of.get(e).copied().filter(|&sl| sl != u32::MAX && hot > 0) {
            Some(sl) => {
                if resident_before.contains(&e) {
                    stats.hits += 1;
                } else {
                    stats.loads += 1;
                }
                route[k * 2] = sl;
            }
            None => {
                stats.cpu += 1;
                cold.push((k / top_k, e, f32::from_bits(route[k * 2 + 1])));
                route[k * 2] = 0;
                route[k * 2 + 1] = 0f32.to_bits();
            }
        }
    }
    Ok(cold)
}

/// Early copies chosen for the next layer (see [`arena_ahead_plan`]).
pub(crate) struct Ahead {
    il: usize,
    loads: Vec<(usize, usize)>,
}

impl Ahead {
    pub(crate) fn none() -> Self {
        Self { il: usize::MAX, loads: Vec::new() }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.loads.is_empty()
    }
}

/// Take the predicted routing of layer `il` (`pred` is its route record `[expert, weight]` per
/// slot, rows of `top_k_pred` picks): start disk read-ahead for every predicted expert that is not
/// resident and pick the ones worth an early VRAM copy. `tick_layer` is the layer being executed.
/// The copies themselves run in [`arena_ahead_copy`], after the CPU's own work, so the read-ahead
/// has time to land.
#[allow(clippy::too_many_arguments)]
pub(crate) fn arena_ahead_plan(
    cache: &std::sync::Mutex<MoeCache>,
    il: usize,
    hot: usize,
    pred: &[u32],
    banks: &[&String],
    inner: &CpuGgufBackend,
    accel: &WgpuAccel,
) -> Ahead {
    let mut mc = cache.lock().unwrap_or_else(|p| p.into_inner());
    let tick = mc.tick;
    let MoeCache { layers, stats, .. } = &mut *mc;
    let Some(arena) = layers.get_mut(il).and_then(Option::as_mut) else { return Ahead::none() };
    let mut ids: Vec<usize> = Vec::new();
    for pair in pred.as_chunks::<2>().0 {
        let e = pair[0] as usize;
        if e < arena.slot_of.len() && !ids.contains(&e) {
            ids.push(e);
        }
    }
    // Layers with no VRAM slots still record the prediction (hit counting) and get read-ahead.
    let loads = arena.plan_ahead(&ids, if hot > 0 { pred_loads_max() } else { 0 }, tick);
    for &e in &ids {
        if !arena.is_resident(e) || loads.iter().any(|&(le, _)| le == e) {
            stats.pred_prefetch += 1;
            for name in banks {
                prefetch_expert(inner, accel, name, e);
            }
        }
    }
    Ahead { il, loads }
}

/// Run the early VRAM copies planned by [`arena_ahead_plan`].
pub(crate) fn arena_ahead_copy(
    cache: &std::sync::Mutex<MoeCache>,
    ahead: &Ahead,
    banks: &[&String],
    inner: &CpuGgufBackend,
    accel: &WgpuAccel,
) -> Result<()> {
    if ahead.loads.is_empty() {
        return Ok(());
    }
    let mut mc = cache.lock().unwrap_or_else(|p| p.into_inner());
    debug_assert!(ahead.il != usize::MAX);
    for &(e, slot) in &ahead.loads {
        for name in banks {
            mc.stats.bytes_loaded += load_expert_slot(inner, accel, name, e, slot)?;
        }
        mc.stats.pred_loads += 1;
    }
    Ok(())
}

/// Start reading routed expert `e` of bank `name` from disk.
fn prefetch_expert(inner: &CpuGgufBackend, accel: &WgpuAccel, name: &str, e: usize) {
    if let (Some(bank), Ok(t)) = (accel.expert_banks.get(name), inner.gguf.tensor(name)) {
        let eb = bank.ty.bytes_for(bank.n_in as u64) * bank.n_out;
        inner.gguf.prefetch(t, e * eb, eb);
    }
}

/// Copy routed expert `e` of bank `name` into VRAM slot `slot`.
fn load_expert_slot(inner: &CpuGgufBackend, accel: &WgpuAccel, name: &str, e: usize, slot: usize) -> Result<u64> {
    let bank = accel.expert_banks.get(name).with_context(|| format!("no expert bank {name}"))?;
    let t = inner.gguf.tensor(name)?;
    let full = inner.gguf.tensor_bytes(t)?;
    let eb = bank.ty.bytes_for(bank.n_in as u64) * bank.n_out;
    let src = full.get(e * eb..(e + 1) * eb).with_context(|| format!("expert {e} out of range in {name}"))?;
    let off = (slot * bank.exp_stride_bytes) as u64;
    if eb % 4 == 0 {
        accel.queue.write_buffer(&bank.chunks[0], off, src);
    } else {
        let mut v = src.to_vec();
        v.resize(eb.div_ceil(4) * 4, 0);
        accel.queue.write_buffer(&bank.chunks[0], off, &v);
    }
    Ok(eb as u64)
}

/// A split segment's readback: the layer's route, its normed FFN input and (when the next layer
/// is predicted) the next layer's predicted route.
pub(crate) struct SegRead {
    pub(crate) route: Vec<u32>,
    pub(crate) xn: Vec<f32>,
    pub(crate) pred: Vec<u32>,
}

/// Map `staging` (already holding the copies, submitted) and split it into a [`SegRead`].
pub(crate) fn read_seg(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    route_words: usize,
    xn_words: usize,
    pred_words: usize,
) -> Result<SegRead> {
    let total = route_words + xn_words + pred_words;
    let slice = staging.slice(..(total * 4) as u64);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().context("wgpu map channel closed")?.context("mapping split-MoE readback")?;
    let out = {
        let mapped = slice.get_mapped_range();
        let words: &[u32] = bytemuck::cast_slice(&mapped);
        SegRead {
            route: words[..route_words].to_vec(),
            xn: words[route_words..route_words + xn_words].iter().map(|&w| f32::from_bits(w)).collect(),
            pred: words[route_words + xn_words..total].to_vec(),
        }
    };
    staging.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hysteresis_keeps_frequent_experts_resident() {
        // 8 experts, 2 slots (experts 0 and 1 resident).
        let mut a = ExpertSlots::new(8, 2);
        let mut tick = 0;
        // Experts 0 and 1 are used a lot.
        for _ in 0..10 {
            tick += 1;
            assert!(a.plan(&[0, 1], 1, tick).is_empty());
        }
        // A single use of expert 5 must not displace either: it goes to the CPU.
        tick += 1;
        assert!(a.plan(&[5, 0], 1, tick).is_empty());
        assert!(!a.is_resident(5));
        // Persistent use of 5 (and not of 1) eventually wins the slot of the colder expert.
        let mut loaded = false;
        for _ in 0..40 {
            tick += 1;
            let l = a.plan(&[5, 0], 1, tick);
            if !l.is_empty() {
                assert_eq!(l[0].0, 5);
                loaded = true;
                break;
            }
        }
        assert!(loaded && a.is_resident(5), "expert 5 never earned a slot");
        assert!(a.is_resident(0), "the busier expert must stay");
    }

    #[test]
    fn never_evicts_what_this_step_uses() {
        let mut a = ExpertSlots::new(6, 2);
        // Cold start: all counts are zero, two newcomers take both slots (best count first).
        let l = a.plan(&[3, 4], 1, 1);
        assert_eq!(l.len(), 2);
        assert!(a.is_resident(3) && a.is_resident(4));
        // Three experts needed, two slots: the third stays on the CPU, nothing used is evicted.
        let l = a.plan(&[3, 4, 5], 1, 2);
        assert!(l.is_empty());
        assert!(a.is_resident(3) && a.is_resident(4) && !a.is_resident(5));
    }

    #[test]
    fn prediction_is_counted_and_loads_early() {
        let mut a = ExpertSlots::new(8, 3);
        // Predict experts 5 and 6 for the next routing: they take the (all zero count) slots.
        let loads = a.plan_ahead(&[5, 6, 0], 4, 1);
        assert_eq!(loads.len(), 2);
        assert!(a.is_resident(5) && a.is_resident(6) && a.is_resident(0));
        // The router then picks 5 and 7: 5 was predicted and early-loaded, 7 was not predicted.
        let (hits, spec_hits) = a.consume_prediction(&[5, 7]);
        assert_eq!((hits, spec_hits), (1, 1));
        // Flags are cleared for the next step.
        assert_eq!(a.consume_prediction(&[5, 6]), (0, 0));
    }

    #[test]
    fn early_loads_spare_busy_and_predicted_slots() {
        let mut a = ExpertSlots::new(8, 2);
        for t in 1..=5 {
            a.plan(&[0, 1], 1, t);
        }
        // Both residents are busy (count ~5): a prediction of one new expert cannot beat 5 * 1.5.
        assert!(a.plan_ahead(&[7], 4, 6).is_empty());
        assert!(a.is_resident(0) && a.is_resident(1));
        // A slot holding a predicted expert is never the victim.
        let mut b = ExpertSlots::new(8, 2);
        let l = b.plan_ahead(&[0, 1, 4], 4, 1);
        assert!(l.is_empty(), "no slot is free of predicted experts: {l:?}");
    }

    #[test]
    fn counts_decay_with_tokens() {
        let mut a = ExpertSlots::new(4, 1);
        a.plan(&[0; 8], 8, 1);
        let c0 = a.counts[0];
        a.plan(&[], 100, 2);
        assert!(a.counts[0] < c0 * 0.7, "100 tokens of decay must shrink counts: {c0} -> {}", a.counts[0]);
    }
}
