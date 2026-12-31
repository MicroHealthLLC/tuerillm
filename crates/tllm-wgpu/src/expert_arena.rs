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
//! * **GPU-only policy (default).** No expert is ever computed on the CPU while an adapter exists:
//!   every routed expert that is not resident is copied into a slot and the GPU waits for the copy
//!   (a counted *stall*). The victim is the slot with the lowest predicted reuse (lookahead
//!   probabilities fused with co-activation by the predictor, plus the decayed use rate) that this
//!   layer does not use; experts predicted within the next `protect_lead` MoE layers are only taken
//!   when every other slot is in use this step. When one step needs more distinct experts than the
//!   layer has slots, the layer runs in *waves*: each wave copies a slot-sized group in and runs on
//!   the GPU, results accumulate. `TLLM_EXPERT_CPU_OVERLAP=1` restores the older CPU/GPU overlap
//!   policy above (cold experts on the CPU while the GPU runs the resident ones).
//! * **Prediction + read-ahead** (Strata `ExpertStream::ahead()` generalized, see
//!   [`crate::expert_predict`]). While split layer `l`'s segment is read back, the routers of the
//!   next few *split* layers (not just `l + 1`, and across dense / Mamba / attention layers in
//!   between) have already been applied to `l`'s residual on the GPU. The host fuses those gate
//!   candidates with per-sequence frequency and cross-layer co-activation priors, sizes the staged
//!   set by confidence, starts `madvise(WILLNEED)` read-ahead for every lead and copies into free
//!   VRAM slots for the nearest leads, before the target layer's own routing arrives. Hits, lead
//!   and coverage are counted in [`ExpertArenaStats`].

use anyhow::{Context, Result};

use crate::backend::WgpuAccel;
use crate::cpu::CpuGgufBackend;
use crate::expert_predict::{ExpertPredictor, MAX_LEAD};

/// Per-token decay of the expert use counts (LocalMaxxer `gmodel.rs:2369`).
pub(crate) const DECAY: f32 = 0.995;
/// A newcomer needs `count > victim * HYST + MARGIN` to take a slot.
const HYST: f32 = 1.5;
const MARGIN: f32 = 0.5;
/// A predicted expert counts as this many uses when competing for a slot.
const SPEC_CREDIT: f32 = 1.0;

/// Slot policy knobs (defaults are LocalMaxxer's `gmodel.rs` values).
#[derive(Clone, Copy, Debug)]
pub struct SlotPolicy {
    /// Per-token decay of the use counts.
    pub decay: f32,
    /// A newcomer needs `count > victim * hyst + margin`.
    pub hyst: f32,
    pub margin: f32,
    /// Early (predicted) copies: `Some(m)` admits an expert when its predicted use probability beats
    /// the victim's per-token use rate by `m` (expected benefit of the copy vs. the eviction).
    /// `None` keeps the count-credit rule.
    pub early_margin: Option<f32>,
    /// GPU-only residency: every needed expert gets a slot (copy-and-wait) instead of running on the CPU.
    pub gpu_only: bool,
}

impl Default for SlotPolicy {
    fn default() -> Self {
        Self { decay: DECAY, hyst: HYST, margin: MARGIN, early_margin: None, gpu_only: !cpu_overlap() }
    }
}

/// `TLLM_EXPERT_CPU_OVERLAP=1` keeps the CPU/GPU overlap path (cold experts computed on the CPU).
pub fn cpu_overlap() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("TLLM_EXPERT_CPU_OVERLAP").is_ok_and(|v| v != "0" && !v.is_empty()))
}

/// Admission rule of host-tier promotions `(hyst, margin)` (`TLLM_TIER_HYST` / `TLLM_TIER_MARGIN`, default 1.0 / 0.5;
/// `TLLM_TIER_HYST=0 TLLM_TIER_MARGIN=0` promotes every miss). A miss is already served in place over PCIe, so a promotion
/// is a second transfer of the same bytes. Offline replay of 768 real-text decode tokens (`tier_replay`, 225 of 512
/// slots): the default cuts promotions from 23.2 to 13.1 per token for 1.6 more misses (hit 0.9517 -> 0.9483), i.e. about
/// 50 MB less PCIe traffic per token.
fn tier_admission() -> Option<(f32, f32)> {
    static V: std::sync::OnceLock<Option<(f32, f32)>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let f = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<f32>().ok());
        let (h, m) = (f("TLLM_TIER_HYST").unwrap_or(1.0), f("TLLM_TIER_MARGIN").unwrap_or(0.5));
        (h > 0.0 || m > 0.0).then_some((h, m))
    })
}

/// Weight of the predicted reuse probability against the decayed use rate in the eviction score.
const REUSE_WEIGHT: f32 = 2.0;
/// Rows of a step the GPU predicts from: decode and speculative-verify steps use every row, a
/// prefill chunk uses its first `PRED_ROWS` rows (the staged set grows with the rows, see
/// [`ExpertPredictor::budget`]).
pub(crate) const PRED_ROWS: usize = 32;

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// Gate candidates the GPU returns per row for a target layer with `top_k` picks; `0` turns
/// prediction off (`TLLM_EXPERT_PREFETCH=0`).
pub(crate) fn pred_cands(top_k: usize, n_experts: usize) -> usize {
    if crate::expert_predict::params().lookahead == 0 {
        return 0;
    }
    (crate::expert_predict::params().cand_mul * top_k).min(n_experts)
}

/// `TLLM_EXPERT_PREFETCH=n` caps the staged experts per row at `n` (in units of `top_k`).
fn pred_cap_mul(top_k: usize) -> Option<f32> {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| env_usize("TLLM_EXPERT_PREFETCH")).filter(|&v| v > 0).map(|v| v as f32 / top_k.max(1) as f32)
}

/// Most speculative VRAM copies per predicted layer (`TLLM_EXPERT_PREFETCH_LOADS`, Strata `pre_max`).
fn pred_loads_max() -> usize {
    static ENV: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| env_usize("TLLM_EXPERT_PREFETCH_LOADS").unwrap_or(4))
}

/// The VRAM expert arena of one split MoE layer: the layer's banks hold `slots` experts.
pub struct ExpertSlots {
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
    /// Longest lead (layers) of any prediction that staged the expert for the coming routing.
    lead_of: Vec<u8>,
    /// Predicted probability that the expert is used by this layer's next routing (best lookahead).
    reuse: Vec<f32>,
    /// Predicted within the next `protect_lead` MoE layers: evicted only when nothing else is free.
    protect: Vec<bool>,
    policy: SlotPolicy,
    /// Decayed number of tokens seen (denominator of the per-token use rate).
    tokens: f32,
}

impl ExpertSlots {
    /// Slots `0..hot` start out holding experts `0..hot` (what the loader uploaded).
    pub fn new(n_experts: usize, hot: usize) -> Self {
        Self::with_policy(n_experts, hot, SlotPolicy::default())
    }

    pub fn with_policy(n_experts: usize, hot: usize, policy: SlotPolicy) -> Self {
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
            lead_of: vec![0; n_experts],
            reuse: vec![0.0; n_experts],
            protect: vec![false; n_experts],
            policy,
            tokens: 0.0,
        }
    }

    /// Decayed per-token use probability of expert `e`.
    fn rate(&self, e: usize) -> f32 {
        self.counts[e] / self.tokens.max(1.0)
    }

    /// Record that a prediction `lead` layers ahead staged `experts` for the coming routing.
    pub(crate) fn note_lead(&mut self, experts: &[usize], lead: usize) {
        for &e in experts {
            if e < self.lead_of.len() {
                self.lead_of[e] = self.lead_of[e].max(lead.min(255) as u8);
            }
        }
    }

    /// `(needed experts any prediction had staged, sum of their leads)`; clears the lead marks.
    pub(crate) fn take_lead_stats(&mut self, needed: &[usize]) -> (u64, u64) {
        let (mut cov, mut sum) = (0, 0);
        for &e in needed {
            if self.lead_of[e] > 0 {
                cov += 1;
                sum += u64::from(self.lead_of[e]);
            }
        }
        self.lead_of.fill(0);
        (cov, sum)
    }

    pub fn is_resident(&self, e: usize) -> bool {
        self.slot_of.get(e).is_some_and(|&s| s != u32::MAX)
    }

    /// Eviction score of expert `e`: decayed use rate plus its predicted reuse (the predictor's
    /// lookahead probability, which already fuses the co-activation prior).
    fn score(&self, e: usize) -> f32 {
        self.rate(e) + REUSE_WEIGHT * self.reuse[e]
    }

    /// Lowest-score slot among those `ok` allows; slots whose expert is predicted within the
    /// protected lead come last (ties: least recently used).
    fn victim(&self, ok: impl Fn(usize) -> bool) -> Option<usize> {
        (0..self.owner.len()).filter(|&s| ok(s)).min_by(|&a, &b| {
            let (ea, eb) = (self.owner[a] as usize, self.owner[b] as usize);
            self.protect[ea]
                .cmp(&self.protect[eb])
                .then(self.score(ea).total_cmp(&self.score(eb)))
                .then(self.last_use[a].cmp(&self.last_use[b]))
        })
    }

    /// Record the predictor's use probabilities for this layer's next routing; `protect` marks
    /// predictions within the protected lead (never evicted while any other slot is free).
    pub fn note_reuse(&mut self, scored: &[(usize, f32)], protect: bool) {
        for &(e, p) in scored {
            if e < self.reuse.len() {
                self.reuse[e] = self.reuse[e].max(p);
                self.protect[e] |= protect;
            }
        }
    }

    /// Number of VRAM slots.
    pub fn slots(&self) -> usize {
        self.owner.len()
    }

    /// Expert id -> slot (`u32::MAX` when not resident).
    pub(crate) fn slot_table(&self) -> &[u32] {
        &self.slot_of
    }

    /// Wave planning (GPU-only, more distinct experts than slots): put `wanted` (at most
    /// [`Self::slots`], all of whose results are already consumed or are the wave itself) into the
    /// lowest-score slots. Returns `(expert, slot)` copies.
    pub fn plan_wave(&mut self, wanted: &[usize], tick: u64) -> Vec<(usize, usize)> {
        let mut taken = vec![false; self.owner.len()];
        let mut loads = Vec::new();
        // Experts of this wave that are already resident keep their slot.
        for &e in wanted {
            if let Some(s) = self.slot_of.get(e).copied().filter(|&s| s != u32::MAX) {
                taken[s as usize] = true;
                self.last_use[s as usize] = tick;
            }
        }
        for &e in wanted {
            if self.slot_of[e] != u32::MAX {
                continue;
            }
            let Some(v) = self.victim(|s| !taken[s]) else { break };
            taken[v] = true;
            self.assign(e, v, tick);
            loads.push((e, v));
        }
        loads
    }

    fn assign(&mut self, e: usize, slot: usize, tick: u64) {
        self.slot_of[self.owner[slot] as usize] = u32::MAX;
        self.owner[slot] = e as u32;
        self.slot_of[e] = slot as u32;
        self.last_use[slot] = tick;
    }

    /// Settle the prediction made for this step against what the router really picked.
    /// `needed` are the distinct routed experts; returns `(hits, spec_hits)`.
    pub fn consume_prediction(&mut self, needed: &[usize]) -> (u64, u64) {
        let (mut hits, mut spec_hits) = (0, 0);
        for &e in needed {
            hits += u64::from(self.predicted[e]);
            spec_hits += u64::from(self.spec[e] && self.is_resident(e));
        }
        self.predicted.fill(false);
        self.spec.fill(false);
        self.reuse.fill(0.0);
        self.protect.fill(false);
        (hits, spec_hits)
    }

    /// Plan one step: `picks` are the experts the router chose (with repeats, one per token and
    /// top-k position) for `n_tokens` tokens. Returns the experts to copy in as `(expert, slot)`;
    /// afterwards every needed expert that got a slot maps through `slot_of`, the rest is left to
    /// the CPU.
    pub fn plan(&mut self, picks: &[usize], n_tokens: usize, tick: u64) -> Vec<(usize, usize)> {
        self.plan_with(picks, n_tokens, tick, self.policy.gpu_only, self.policy.hyst, self.policy.margin)
    }

    /// Host-tier decode step: a miss is already served in place over PCIe, so promoting it into a slot only pays when
    /// the expert is used again. A newcomer takes a slot only if `count > victim * hyst + margin` (admission control).
    pub(crate) fn plan_tier(&mut self, picks: &[usize], tick: u64, hyst: f32, margin: f32) -> Vec<(usize, usize)> {
        self.plan_with(picks, 1, tick, false, hyst, margin)
    }

    fn plan_with(
        &mut self,
        picks: &[usize],
        n_tokens: usize,
        tick: u64,
        gpu_only: bool,
        hyst: f32,
        margin: f32,
    ) -> Vec<(usize, usize)> {
        let decay = self.policy.decay.powi(n_tokens.min(i32::MAX as usize) as i32);
        for c in &mut self.counts {
            *c *= decay;
        }
        self.tokens = self.tokens * decay + n_tokens as f32;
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
        if gpu_only {
            // Every needed expert gets a slot the step does not use (no hysteresis: the GPU waits
            // for the copy rather than the CPU computing). What finds no slot runs in waves.
            for e in missing {
                let Some(v) = self.victim(|s| self.last_use[s] < tick) else { break };
                self.assign(e, v, tick);
                loads.push((e, v));
            }
            return loads;
        }
        for e in missing {
            let Some(v) = self.victim(|s| self.last_use[s] < tick) else { break };
            if self.counts[e] <= self.counts[self.owner[v] as usize] * hyst + margin {
                continue;
            }
            self.assign(e, v, tick);
            loads.push((e, v));
        }
        loads
    }

    /// Like [`Self::plan_ahead`] for predictions with a use probability: `predicted` holds
    /// `(expert, p_use)` best first. Under [`SlotPolicy::early_margin`] an expert takes the slot of
    /// the coldest unpredicted expert only when `p_use` beats that expert's per-token use rate by
    /// the margin (what the copy saves now vs. what the eviction costs later).
    pub fn plan_ahead_conf(&mut self, predicted: &[(usize, f32)], max_loads: usize, tick: u64) -> Vec<(usize, usize)> {
        let Some(margin) = self.policy.early_margin else {
            let ids: Vec<usize> = predicted.iter().map(|p| p.0).collect();
            return self.plan_ahead(&ids, max_loads, tick);
        };
        self.predicted.fill(false);
        for &(e, _) in predicted {
            self.predicted[e] = true;
        }
        let mut loads = Vec::new();
        for &(e, p) in predicted {
            if loads.len() >= max_loads {
                break;
            }
            if self.slot_of[e] != u32::MAX {
                continue;
            }
            let Some(v) = self.victim(|s| self.last_use[s] < tick && !self.predicted[self.owner[s] as usize]) else {
                break;
            };
            if p <= self.rate(self.owner[v] as usize) + margin {
                continue;
            }
            self.assign(e, v, tick);
            self.spec[e] = true;
            loads.push((e, v));
        }
        loads
    }

    /// Mark `predicted` (distinct, best first) as expected for this layer's next routing and
    /// choose up to `max_loads` of the non-resident ones to copy in early. Slots used at `tick`
    /// and slots holding other predicted experts are never taken. Returns `(expert, slot)`.
    pub fn plan_ahead(&mut self, predicted: &[usize], max_loads: usize, tick: u64) -> Vec<(usize, usize)> {
        // Early copies from an earlier, longer-lead prediction stay marked until the routing settles them.
        self.predicted.fill(false);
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

/// Expert arenas of every split MoE layer, the predictor over them, plus hit counters for the
/// engine report.
#[derive(Default)]
pub(crate) struct MoeCache {
    layers: Vec<Option<ExpertSlots>>,
    tick: u64,
    pub(crate) stats: ExpertArenaStats,
    /// Predictor over the split layers (ordinal = position among split layers).
    predictor: Option<ExpertPredictor>,
    ord_of: Vec<Option<usize>>,
    layer_of: Vec<usize>,
    /// `top_k` per split-layer ordinal.
    top_k: Vec<usize>,
    /// Predictions up to this many MoE layers ahead protect their experts from eviction
    /// (copy latency over per-layer compute, measured; `0` = not measured yet, use the lookahead).
    protect_lead: usize,
    /// Smoothed host time of one expert copy and of one layer's compute (ns), for `protect_lead`.
    copy_ns: f64,
    layer_ns: f64,
    /// `(early loads, early loads used)` at the start of the current margin window.
    margin_win: (u64, u64),
}

/// Routed expert uses on split layers: already in VRAM, copied into VRAM, or run on the CPU; plus
/// how well the multi-layer prediction did and how many host turns overlapped the GPU.
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct ExpertArenaStats {
    pub(crate) hits: u64,
    pub(crate) loads: u64,
    pub(crate) cpu: u64,
    pub(crate) bytes_loaded: u64,
    /// Distinct routed experts on layers that had a prediction made for them.
    pub(crate) pred_needed: u64,
    /// Of those, experts the nearest prediction had staged.
    pub(crate) pred_hits: u64,
    /// Experts copied into VRAM ahead of their routing.
    pub(crate) pred_loads: u64,
    /// Early copies that the routing then used.
    pub(crate) pred_load_hits: u64,
    /// Experts whose disk read-ahead was started from a prediction.
    pub(crate) pred_prefetch: u64,
    /// Split layers whose resident-expert work was submitted before the CPU computed the rest.
    pub(crate) overlapped: u64,
    /// Decode-sized routings on split layers, and those that had at least one prediction.
    pub(crate) routings: u64,
    pub(crate) routings_predicted: u64,
    /// Routed experts that any prediction (of any lead) had staged, and the sum of their leads in
    /// split layers (`pred_lead_sum / pred_covered` = mean lead of correct predictions).
    pub(crate) pred_covered: u64,
    pub(crate) pred_lead_sum: u64,
    /// Predictions issued with a lead of more than one layer.
    pub(crate) pred_far: u64,
    /// Tokens run through the graph since load (denominator of the per-token counters).
    pub(crate) tokens: u64,
    /// Layer routings where the GPU waited on at least one demand copy (expert or streamed
    /// dense layer), and the host time those copies took.
    pub(crate) stalls: u64,
    pub(crate) stall_ns: u64,
    /// MoE layers that needed more than one wave of slot-sized groups on the GPU.
    pub(crate) waves: u64,
    /// MoE layers with experts computed on the CPU (`TLLM_EXPERT_CPU_OVERLAP`, or no GPU kernel).
    pub(crate) cpu_layers: u64,
    /// Host-tier decode (see [`crate::host_tier`]): routed expert uses served from a VRAM slot, served in place
    /// from host memory over PCIe (no stall), and experts promoted into slots after a token.
    pub(crate) tier_hits: u64,
    pub(crate) tier_misses: u64,
    pub(crate) tier_promoted: u64,
    /// Current early-copy admission margin (see [`MoeCache::adapt_margin`]); `-1` = count-credit rule.
    pub(crate) early_margin: f32,
}

/// Host-turn phase timers (ns, process-wide): 0 = wait for the segment readback, 1 = routing + demand copies,
/// 2 = prediction planning, 3 = early (ahead) copies, 4 = waves, 5 = `madvise` read-ahead calls, 6 = `write_buffer` copy calls.
pub(crate) static PHASE_NS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Add the time since `t0` to phase `i` of [`PHASE_NS`].
pub(crate) fn phase_add(i: usize, t0: std::time::Instant) {
    PHASE_NS[i].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

impl MoeCache {
    /// One arena per layer that splits: `Some((n_experts, hot, top_k))`.
    pub(crate) fn new(layers: impl Iterator<Item = Option<(usize, usize, usize)>>) -> Self {
        Self::with_policy(
            layers,
            SlotPolicy { early_margin: crate::expert_predict::params().early_margin, ..SlotPolicy::default() },
        )
    }

    pub(crate) fn with_policy(layers: impl Iterator<Item = Option<(usize, usize, usize)>>, policy: SlotPolicy) -> Self {
        let layers: Vec<Option<(usize, usize, usize)>> = layers.collect();
        let mut ord_of = vec![None; layers.len()];
        let mut layer_of = Vec::new();
        let mut shapes = Vec::new();
        for (il, l) in layers.iter().enumerate() {
            if let Some((n, _, k)) = *l {
                ord_of[il] = Some(layer_of.len());
                layer_of.push(il);
                shapes.push((n, k));
            }
        }
        let predictor =
            (!shapes.is_empty()).then(|| ExpertPredictor::new(&shapes, crate::expert_predict::params().clone()));
        Self {
            layers: layers.iter().map(|l| l.map(|(n, hot, _)| ExpertSlots::with_policy(n, hot, policy))).collect(),
            predictor,
            ord_of,
            layer_of,
            top_k: shapes.iter().map(|s| s.1).collect(),
            stats: ExpertArenaStats { early_margin: policy.early_margin.unwrap_or(-1.0), ..Default::default() },
            ..Default::default()
        }
    }

    /// Current expert -> slot table of split layer `il`.
    pub(crate) fn slot_table(&self, il: usize) -> Option<&[u32]> {
        self.layers.get(il)?.as_ref().map(ExpertSlots::slot_table)
    }

    /// One decode token of a host-tier layer ran with the slot table as it was; `picks` are its routed experts.
    /// Counts the uses, then plans which of the missed experts take a slot for the next token (decayed use counts,
    /// the same policy as [`arena_route`]) and returns those `(expert, slot)` copies.
    pub(crate) fn tier_observe(&mut self, il: usize, picks: &[usize]) -> Vec<(usize, usize)> {
        self.tick += 1;
        let tick = self.tick;
        let Some(arena) = self.layers.get_mut(il).and_then(Option::as_mut) else { return Vec::new() };
        let hits = picks.iter().filter(|&&e| arena.is_resident(e)).count() as u64;
        self.stats.tier_hits += hits;
        self.stats.tier_misses += picks.len() as u64 - hits;
        let loads = match tier_admission() {
            Some((h, m)) => arena.plan_tier(picks, tick, h, m),
            None => arena.plan(picks, 1, tick),
        };
        self.stats.tier_promoted += loads.len() as u64;
        loads
    }

    pub(crate) fn count_overlap(&mut self) {
        self.stats.overlapped += 1;
    }

    /// Feed one measured layer: `copies` expert copies took `copy_ns` in total; the layer's
    /// segment (everything between two split points) took `layer_ns`. Sets how many MoE layers
    /// ahead a prediction protects its experts: the copy has to land before the layer needing it
    /// runs, so `ceil(copy latency / layer time)` layers of lead.
    pub(crate) fn note_timing(&mut self, copies: u64, copy_ns: u64, layer_ns: u64) {
        let ema = |old: f64, new: f64| if old == 0.0 { new } else { old * 0.9 + new * 0.1 };
        if copies > 0 {
            self.copy_ns = ema(self.copy_ns, copy_ns as f64 / copies as f64);
        }
        if layer_ns > 0 {
            self.layer_ns = ema(self.layer_ns, layer_ns as f64);
        }
        if self.copy_ns > 0.0 && self.layer_ns > 0.0 {
            let la = crate::expert_predict::params().lookahead.clamp(1, MAX_LEAD);
            // A layer's worth of misses (top_k copies at the slowest) against one layer of compute.
            let per_layer = self.copy_ns * self.top_k.first().copied().unwrap_or(1) as f64;
            self.protect_lead = ((per_layer / self.layer_ns).ceil() as usize).clamp(1, la);
        }
        self.adapt_margin();
    }

    /// Adaptive early-copy margin. An early copy that the routing then uses saves a demand stall; one it does not
    /// use is wasted PCIe time, and on one queue (copy and compute cannot overlap) a wasted copy costs as much as a
    /// useful one saves. So the admission margin follows the measured waste over windows of 256 early copies:
    /// above 35% wasted raise it (fewer, surer copies), below 15% lower it. A model that sits in the page cache
    /// wastes most early copies (84% at margin 0.1 on Qwen3-Coder-Next) and ends up near 0.6, which cut early
    /// traffic from 157 to 41 MB/token there; a disk-bound model whose copies are mostly used drifts to 0.
    pub(crate) fn adapt_margin(&mut self) {
        if !crate::expert_predict::params().adapt_margin {
            return;
        }
        let (loads, used) = (self.stats.pred_loads, self.stats.pred_load_hits);
        let dl = loads.saturating_sub(self.margin_win.0);
        if dl < 256 {
            return;
        }
        let waste = 1.0 - used.saturating_sub(self.margin_win.1) as f32 / dl as f32;
        self.margin_win = (loads, used);
        let Some(cur) = self.layers.iter().flatten().find_map(|l| l.policy.early_margin) else { return };
        let next = if waste > 0.35 {
            cur + 0.05
        } else if waste < 0.15 {
            cur - 0.05
        } else {
            cur
        }
        .clamp(0.0, 1.0);
        for l in self.layers.iter_mut().flatten() {
            l.policy.early_margin = Some(next);
        }
        self.stats.early_margin = next;
    }

    /// Next split layers after `il` worth predicting, as `(layer, lead in split layers)`.
    pub(crate) fn lookahead(&self, il: usize) -> Vec<(usize, usize)> {
        let Some(Some(o)) = self.ord_of.get(il) else { return Vec::new() };
        let la = crate::expert_predict::params().lookahead.min(MAX_LEAD);
        (1..=la).filter_map(|d| self.layer_of.get(o + d).map(|&l| (l, d))).collect()
    }
}

/// One extra group of experts a layer runs on the GPU when a step needs more distinct experts than
/// the layer has slots: copy `loads` in, then run the layer with `route`.
pub(crate) struct Wave {
    pub(crate) loads: Vec<(usize, usize)>,
    /// `[slot u32, weight f32]` per pick; picks outside the wave carry weight 0.
    pub(crate) route: Vec<u32>,
}

/// What [`arena_route`] leaves to the caller.
#[derive(Default)]
pub(crate) struct RouteOut {
    /// `(token, expert, weight)` for the CPU (empty under the GPU-only policy).
    pub(crate) cold: Vec<(usize, usize, f32)>,
    /// Further GPU waves, run after the first (in `route`) has been submitted.
    pub(crate) waves: Vec<Wave>,
    /// Demand copies of this routing and the host time they took (what the GPU waited for).
    pub(crate) copies: u64,
    pub(crate) copy_ns: u64,
}

/// Map one split layer's routing onto its VRAM arena: copy routed experts that are not resident
/// into slots the policy frees, rewrite `route` (`[expert u32, weight f32]` per slot) to slot
/// indices. Under the GPU-only policy everything lands in a slot or a later [`Wave`]; under the
/// overlap policy the assignments left for the CPU come back as `cold` (masked in `route`: weight
/// 0, slot 0).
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
) -> Result<RouteOut> {
    let n_slots = route.len() / 2;
    let mut mc = cache.lock().unwrap_or_else(|p| p.into_inner());
    mc.tick += 1;
    let tick = mc.tick;
    let MoeCache { layers, stats, predictor, ord_of, .. } = &mut *mc;
    let arena = layers.get_mut(il).and_then(Option::as_mut).context("split MoE layer without an expert arena")?;
    let picks: Vec<usize> = (0..n_slots).map(|k| route[k * 2] as usize).collect();
    if let (Some(pr), Some(Some(o))) = (predictor.as_mut(), ord_of.get(il)) {
        pr.observe(*o, &picks, n_slots / top_k.max(1));
    }
    let mut needed = picks.clone();
    needed.sort_unstable();
    needed.dedup();
    needed.retain(|&e| e < arena.slot_of.len());
    let resident_before: std::collections::HashSet<usize> =
        needed.iter().copied().filter(|&e| arena.is_resident(e)).collect();
    let (covered, lead_sum) = arena.take_lead_stats(&needed);
    let (pred_hits, pred_load_hits) = arena.consume_prediction(&needed);
    stats.routings += 1;
    stats.routings_predicted += u64::from(pred_hits > 0 || covered > 0 || pred_load_hits > 0);
    stats.pred_needed += needed.len() as u64;
    stats.pred_hits += pred_hits;
    stats.pred_load_hits += pred_load_hits;
    stats.pred_covered += covered;
    stats.pred_lead_sum += lead_sum;
    let mut out = RouteOut::default();
    let t_copy = std::time::Instant::now();
    if hot > 0 {
        let loads = arena.plan(&picks, n_slots / top_k.max(1), tick);
        // Start every disk read first so they overlap, then copy.
        for &(e, _) in &loads {
            for name in banks {
                prefetch_expert(inner, accel, name, e);
            }
        }
        out.copies += loads.len() as u64;
        for (e, slot) in loads {
            for name in banks {
                stats.bytes_loaded += load_expert_slot(inner, accel, name, e, slot)?;
            }
        }
        flush_slot_copies(accel);
    }
    out.copy_ns = t_copy.elapsed().as_nanos() as u64;
    if out.copies > 0 {
        stats.stalls += 1;
        stats.stall_ns += out.copy_ns;
    }
    let gpu_only = arena.policy.gpu_only && hot > 0;
    // Experts the first wave covers: everything resident after planning.
    let in_first: std::collections::HashSet<usize> = needed.iter().copied().filter(|&e| arena.is_resident(e)).collect();
    let full_route: Vec<u32> = route.to_vec();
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
            None if gpu_only => {
                // A later wave runs it on the GPU; count it like a copy.
                stats.loads += 1;
                route[k * 2] = 0;
                route[k * 2 + 1] = 0f32.to_bits();
            }
            None => {
                stats.cpu += 1;
                out.cold.push((k / top_k, e, f32::from_bits(route[k * 2 + 1])));
                route[k * 2] = 0;
                route[k * 2 + 1] = 0f32.to_bits();
            }
        }
    }
    if gpu_only {
        let mut rest: Vec<usize> = needed.iter().copied().filter(|e| !in_first.contains(e)).collect();
        rest.sort_by(|&a, &b| arena.counts[b].total_cmp(&arena.counts[a]).then(a.cmp(&b)));
        let slots = arena.slots().max(1);
        while !rest.is_empty() {
            let chunk: Vec<usize> = rest.drain(..slots.min(rest.len())).collect();
            let loads = arena.plan_wave(&chunk, tick);
            let mut wr = full_route.clone();
            for k in 0..n_slots {
                let e = full_route[k * 2] as usize;
                if chunk.contains(&e) {
                    wr[k * 2] = arena.slot_of[e];
                } else {
                    wr[k * 2] = 0;
                    wr[k * 2 + 1] = 0f32.to_bits();
                }
            }
            out.waves.push(Wave { loads, route: wr });
        }
        if !out.waves.is_empty() {
            stats.waves += 1;
        }
    } else if !out.cold.is_empty() {
        stats.cpu_layers += 1;
    }
    Ok(out)
}

/// Copy a [`Wave`]'s experts into their slots (the GPU waits for them; counted as a stall).
pub(crate) fn arena_wave_load(
    cache: &std::sync::Mutex<MoeCache>,
    wave: &Wave,
    banks: &[&String],
    inner: &CpuGgufBackend,
    accel: &WgpuAccel,
) -> Result<()> {
    let t = std::time::Instant::now();
    let mut bytes = 0;
    for &(e, _) in &wave.loads {
        for name in banks {
            prefetch_expert(inner, accel, name, e);
        }
    }
    for &(e, slot) in &wave.loads {
        for name in banks {
            bytes += load_expert_slot(inner, accel, name, e, slot)?;
        }
    }
    flush_slot_copies(accel);
    let mut mc = cache.lock().unwrap_or_else(|p| p.into_inner());
    mc.stats.bytes_loaded += bytes;
    mc.stats.stalls += 1;
    mc.stats.stall_ns += t.elapsed().as_nanos() as u64;
    Ok(())
}

/// `(layer, [(expert, slot)], bank names)` of one layer's early copies.
type AheadItem = (usize, Vec<(usize, usize)>, Vec<String>);

/// Early copies chosen for upcoming layers (see [`arena_ahead_plan`]).
pub(crate) struct Ahead {
    /// `(layer, [(expert, slot)], bank names)`.
    items: Vec<AheadItem>,
}

impl Ahead {
    pub(crate) fn none() -> Self {
        Self { items: Vec::new() }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.items.iter().all(|i| i.1.is_empty())
    }
}

/// One predicted layer: the GPU's gate candidates for it (`rows x cands` `[expert, prob]` words).
pub(crate) struct PredTarget<'a> {
    pub(crate) il: usize,
    /// Lead in split layers.
    pub(crate) lead: usize,
    /// VRAM slots of the target layer (`0` = none: read-ahead only).
    pub(crate) hot: usize,
    pub(crate) banks: Vec<&'a String>,
    pub(crate) words: &'a [u32],
}

/// Fuse the GPU's gate candidates for each target layer with the predictor's priors, start disk
/// read-ahead for the staged experts (every lead) and pick VRAM copies for the near leads.
/// `rows` is the step's token count. The copies run in [`arena_ahead_copy`], after the CPU's own
/// work, so the read-ahead has time to land.
pub(crate) fn arena_ahead_plan(
    cache: &std::sync::Mutex<MoeCache>,
    targets: &[PredTarget],
    rows: usize,
    inner: &CpuGgufBackend,
    accel: &WgpuAccel,
) -> Ahead {
    let mut mc = cache.lock().unwrap_or_else(|p| p.into_inner());
    let tick = mc.tick;
    let MoeCache { layers, stats, predictor, ord_of, top_k, protect_lead, .. } = &mut *mc;
    let mut out = Ahead::none();
    let Some(pr) = predictor.as_ref() else { return out };
    let vram_lead = pr.params.vram_lead;
    let protect_lead = if *protect_lead == 0 { pr.params.lookahead.clamp(1, MAX_LEAD) } else { *protect_lead };
    // Farthest first: the nearest (most accurate) prediction settles the slot flags last.
    let mut order: Vec<&PredTarget> = targets.iter().collect();
    order.sort_by_key(|a| std::cmp::Reverse(a.lead));
    for t in order {
        let (Some(Some(o)), Some(arena)) = (ord_of.get(t.il), layers.get_mut(t.il).and_then(Option::as_mut)) else {
            continue;
        };
        let n = arena.slot_of.len();
        let mut gate: std::collections::HashMap<usize, f32> = std::collections::HashMap::new();
        for pair in t.words.as_chunks::<2>().0 {
            let e = pair[0] as usize;
            if e < n {
                *gate.entry(e).or_default() += f32::from_bits(pair[1]).max(0.0);
            }
        }
        let mut gate: Vec<(usize, f32)> = gate.into_iter().collect();
        gate.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let ranked = pr.rank(*o, t.lead, &gate);
        let k = pr.budget(*o, &ranked, rows, pred_cap_mul(top_k[*o]));
        let sel: Vec<usize> = ranked.iter().take(k).map(|r| r.0).collect();
        if sel.is_empty() {
            continue;
        }
        stats.pred_far += u64::from(t.lead > 1);
        arena.note_lead(&sel, t.lead);
        let max_loads = if t.hot > 0 && t.lead <= vram_lead { pred_loads_max() } else { 0 };
        // Predicted use probability of each staged expert (the scores sum to 1 over `top_k` picks).
        let tk = top_k[*o] as f32;
        let scored: Vec<(usize, f32)> = ranked.iter().take(k).map(|r| (r.0, (r.1 * tk).min(1.0))).collect();
        arena.note_reuse(&scored, t.lead <= protect_lead);
        let loads = arena.plan_ahead_conf(&scored, max_loads, tick);
        for &e in &sel {
            if !arena.is_resident(e) || loads.iter().any(|&(le, _)| le == e) {
                stats.pred_prefetch += 1;
                for name in &t.banks {
                    prefetch_expert(inner, accel, name, e);
                }
            }
        }
        if !loads.is_empty() {
            out.items.push((t.il, loads, t.banks.iter().map(|n| (*n).clone()).collect()));
        }
    }
    out
}

/// Run the early VRAM copies planned by [`arena_ahead_plan`].
pub(crate) fn arena_ahead_copy(
    cache: &std::sync::Mutex<MoeCache>,
    ahead: &Ahead,
    inner: &CpuGgufBackend,
    accel: &WgpuAccel,
) -> Result<()> {
    if ahead.is_empty() {
        return Ok(());
    }
    let mut mc = cache.lock().unwrap_or_else(|p| p.into_inner());
    for (_, loads, banks) in &ahead.items {
        for &(e, slot) in loads {
            for name in banks {
                mc.stats.bytes_loaded += load_expert_slot(inner, accel, name, e, slot)?;
            }
            mc.stats.pred_loads += 1;
        }
    }
    flush_slot_copies(accel);
    Ok(())
}

/// Start reading routed expert `e` of bank `name` from disk.
fn prefetch_expert(inner: &CpuGgufBackend, accel: &WgpuAccel, name: &str, e: usize) {
    if has_host_src(accel, name) {
        return;
    }
    let t0 = std::time::Instant::now();
    prefetch_expert_inner(inner, accel, name, e);
    phase_add(5, t0);
}

/// Experts whose bytes are already known to be in the OS page cache: `(hash of bank name, expert)`.
static WARM: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<(u64, usize)>>> =
    std::sync::OnceLock::new();

/// Whether `madvise(WILLNEED)` can be skipped for experts that were already read ahead once. True when the whole
/// model fits comfortably in RAM (the page cache then keeps it); the call walks every page of a ~2 MiB expert and
/// cost more host time than the copies themselves (`TLLM_EXPERT_READAHEAD_ALWAYS=1` restores it).
fn readahead_once(gguf: &tllm_gguf::Gguf) -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        if std::env::var("TLLM_EXPERT_READAHEAD_ALWAYS").is_ok_and(|v| v == "1") {
            return false;
        }
        let total = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| {
                m.lines()
                    .find_map(|l| l.strip_prefix("MemTotal:")?.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
            })
            .map_or(0, |kb| kb * 1024);
        gguf.total_tensor_bytes().saturating_mul(3) / 2 < total
    })
}

/// Set once the background whole-bank read-ahead finished (every expert is then in the page cache).
static ALL_WARM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// SSD -> RAM tier for models that fit in RAM: stream every routed-expert bank into the page cache on a background
/// thread in large slices (one big sequential read per slice instead of ~100 us of `madvise` per first-touch expert
/// on the decode path).
fn warm_all_banks(gguf: &std::sync::Arc<tllm_gguf::Gguf>) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let g = gguf.clone();
        let _ = std::thread::Builder::new().name("tllm-warm".into()).spawn(move || {
            const SLICE: usize = 128 << 20;
            for t in g.tensors.iter().filter(|t| t.name.contains("_exps")) {
                let n = t.n_bytes();
                let mut off = 0;
                while off < n {
                    let len = SLICE.min(n - off);
                    g.prefetch(t, off, len);
                    off += len;
                }
            }
            ALL_WARM.store(true, std::sync::atomic::Ordering::Release);
        });
    });
}

/// Decode steps skip the multi-layer prediction (extra router matvec + top-k per target and layer on the GPU, plan and
/// early copies on the host) once the whole model sits in the page cache: a demand copy then costs one PCIe
/// transfer and the prediction no longer hides any disk latency (`TLLM_EXPERT_DECODE_LOOKAHEAD=1` keeps it).
pub(crate) fn skip_decode_lookahead() -> bool {
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*FORCE.get_or_init(|| std::env::var("TLLM_EXPERT_DECODE_LOOKAHEAD").is_ok_and(|v| v == "1"))
        && ALL_WARM.load(std::sync::atomic::Ordering::Acquire)
}

fn prefetch_expert_inner(inner: &CpuGgufBackend, accel: &WgpuAccel, name: &str, e: usize) {
    if readahead_once(&inner.gguf) {
        warm_all_banks(&inner.gguf);
        if ALL_WARM.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        name.hash(&mut h);
        let key = (h.finish(), e);
        let mut warm = WARM.get_or_init(Default::default).lock().unwrap_or_else(|p| p.into_inner());
        if !warm.insert(key) {
            return;
        }
    }
    if let (Some(bank), Ok(t)) = (accel.expert_banks.get(name), inner.gguf.tensor(name)) {
        let eb = bank.ty.bytes_for(bank.n_in as u64) * bank.n_out;
        inner.gguf.prefetch(t, e * eb, eb);
    }
}

/// `TLLM_TIER_PICKS=<file>`: append every host-tier decode token's routing as text, one line per token:
/// `n_tiered top_k` then the picks of each layer in order. Input of the `tier_replay` example (offline policy tuning).
pub(crate) fn dump_tier_picks(n_tiered: usize, stride: usize, words: &[u32], top_k_of: &dyn Fn(usize) -> usize) {
    static F: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let Some(f) = F.get_or_init(|| {
        let p = std::env::var("TLLM_TIER_PICKS").ok()?;
        std::fs::OpenOptions::new().create(true).append(true).open(p).ok().map(std::sync::Mutex::new)
    }) else {
        return;
    };
    use std::io::Write;
    let mut line = format!("{n_tiered}");
    for o in 0..n_tiered {
        let k = top_k_of(o);
        line.push_str(&format!(" |{k}"));
        for e in &words[o * stride..o * stride + k] {
            line.push_str(&format!(" {e}"));
        }
    }
    let _ = writeln!(f.lock().unwrap_or_else(|p| p.into_inner()), "{line}");
}

/// One recorded expert -> slot copy from a host mirror (see [`WgpuAccel::host_src`]).
pub(crate) struct SlotCopy {
    /// Hash of the bank name (groups the copies of one bank).
    key: u64,
    src: wgpu::Buffer,
    src_off: u64,
    dst: wgpu::Buffer,
    dst_off: u64,
    size: u64,
}

/// Submit the slot copies recorded since the last flush as one command buffer (queue order keeps them ahead of any
/// later dispatch). Call after a batch of [`load_expert_slot`]s and before the compute that reads the slots.
pub(crate) fn flush_slot_copies(accel: &WgpuAccel) {
    let mut copies = std::mem::take(&mut *accel.pending_copies.lock().unwrap_or_else(|p| p.into_inner()));
    // Group per destination bank, ascending slot (stable: a repeated slot keeps its order).
    copies.sort_by_key(|c| (c.key, c.dst_off));
    if copies.is_empty() {
        return;
    }
    let t0 = std::time::Instant::now();
    let mut enc = accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("slot_copies") });
    // Merge neighbours (same buffers, consecutive offsets) into one copy: gate/up/down of adjacent slots.
    let mut i = 0;
    while i < copies.len() {
        let c = &copies[i];
        let mut size = c.size;
        let mut j = i + 1;
        while j < copies.len()
            && copies[j].src == c.src
            && copies[j].dst == c.dst
            && copies[j].src_off == c.src_off + size
            && copies[j].dst_off == c.dst_off + size
        {
            size += copies[j].size;
            j += 1;
        }
        enc.copy_buffer_to_buffer(&c.src, c.src_off, &c.dst, c.dst_off, size);
        i = j;
    }
    accel.queue.submit(Some(enc.finish()));
    phase_add(6, t0);
}

/// Whether routed bank `name` has a host-RAM mirror (copies then run as GPU DMA, no disk read-ahead needed).
fn has_host_src(accel: &WgpuAccel, name: &str) -> bool {
    accel.host_src.read().unwrap_or_else(|p| p.into_inner()).contains_key(name)
}

/// Copy routed expert `e` of bank `name` into VRAM slot `slot`. From a host mirror the copy is only recorded
/// ([`flush_slot_copies`] submits it); otherwise it is a `write_buffer` from the mapped file.
fn load_expert_slot(inner: &CpuGgufBackend, accel: &WgpuAccel, name: &str, e: usize, slot: usize) -> Result<u64> {
    let bank = accel.expert_banks.get(name).with_context(|| format!("no expert bank {name}"))?;
    let eb = bank.ty.bytes_for(bank.n_in as u64) * bank.n_out;
    if let Some((src, stride)) = accel.host_src.read().unwrap_or_else(|p| p.into_inner()).get(name) {
        let stride = *stride as u64;
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        name.hash(&mut h);
        accel.pending_copies.lock().unwrap_or_else(|p| p.into_inner()).push(SlotCopy {
            key: h.finish(),
            src: src.clone(),
            src_off: e as u64 * stride,
            dst: bank.chunks[0].buf.clone(),
            dst_off: bank.chunks[0].off + slot as u64 * stride,
            size: stride,
        });
        return Ok(eb as u64);
    }
    let t = inner.gguf.tensor(name)?;
    let full = inner.gguf.tensor_bytes(t)?;
    let src = full.get(e * eb..(e + 1) * eb).with_context(|| format!("expert {e} out of range in {name}"))?;
    let off = (slot * bank.exp_stride_bytes) as u64;
    // Pads to the bank stride and appends the NVFP4 expert's scale tail.
    let t0 = std::time::Instant::now();
    accel.queue.write_buffer(&bank.chunks[0].buf, bank.chunks[0].off + off, &bank.pack_expert(e, src));
    phase_add(6, t0);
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
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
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

    /// The CPU/GPU overlap policy (hysteresis, cold experts on the CPU).
    fn legacy() -> SlotPolicy {
        SlotPolicy { gpu_only: false, ..SlotPolicy::default() }
    }

    fn gpu_only() -> SlotPolicy {
        SlotPolicy { gpu_only: true, ..SlotPolicy::default() }
    }

    #[test]
    fn gpu_only_gives_every_needed_expert_a_slot_without_hysteresis() {
        let mut a = ExpertSlots::with_policy(8, 2, gpu_only());
        for t in 1..=10 {
            assert!(a.plan(&[0, 1], 1, t).is_empty());
        }
        // A single use of expert 5 (cold count) still gets a slot: nothing runs on the CPU.
        let l = a.plan(&[5, 0], 1, 11);
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].0, 5);
        assert!(a.is_resident(5) && a.is_resident(0), "the expert this step uses is never the victim");
        assert!(!a.is_resident(1), "the idle slot is taken");
    }

    #[test]
    fn gpu_only_evicts_the_lowest_predicted_reuse_and_spares_protected() {
        let mut a = ExpertSlots::with_policy(8, 3, gpu_only());
        // All three residents equally used; 1 is predicted for the next layers, 2 is predicted with a low probability.
        for t in 1..=4 {
            a.plan(&[0, 1, 2], 1, t);
        }
        a.note_reuse(&[(1, 0.9)], true);
        a.note_reuse(&[(2, 0.3)], false);
        let l = a.plan(&[5], 1, 5);
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].0, 5);
        assert!(a.is_resident(1), "predicted within the protected lead: kept");
        assert!(a.is_resident(2), "predicted reuse beats the unpredicted expert");
        assert!(!a.is_resident(0), "lowest predicted reuse goes");
    }

    #[test]
    fn gpu_only_grows_by_evicting_protected_when_all_slots_are_pinned() {
        let mut a = ExpertSlots::with_policy(8, 2, gpu_only());
        a.plan(&[0, 1], 1, 1);
        a.note_reuse(&[(0, 0.9), (1, 0.2)], true);
        // Next step needs 5 but both residents are protected: the lowest-reuse one is taken.
        let l = a.plan(&[5], 1, 2);
        assert_eq!(l.len(), 1);
        assert!(a.is_resident(0) && !a.is_resident(1));
    }

    #[test]
    fn gpu_only_waves_cover_more_experts_than_slots() {
        let mut a = ExpertSlots::with_policy(8, 2, gpu_only());
        // Four distinct experts, two slots (0 and 1 resident and used): nothing is free, the rest run in waves.
        let l = a.plan(&[0, 1, 2, 3], 1, 1);
        assert!(l.is_empty());
        let rest: Vec<usize> = (0..4).filter(|&e| !a.is_resident(e)).collect();
        assert_eq!(rest.len(), 2);
        let w = a.plan_wave(&rest, 1);
        assert_eq!(w.len(), 2);
        assert!(rest.iter().all(|&e| a.is_resident(e)), "the wave's experts all hold distinct slots");
        let mut slots: Vec<usize> = w.iter().map(|x| x.1).collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), 2);
    }

    #[test]
    fn hysteresis_keeps_frequent_experts_resident() {
        // 8 experts, 2 slots (experts 0 and 1 resident).
        let mut a = ExpertSlots::with_policy(8, 2, legacy());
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
        let mut a = ExpertSlots::with_policy(6, 2, legacy());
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
        let mut a = ExpertSlots::with_policy(8, 2, legacy());
        for t in 1..=5 {
            a.plan(&[0, 1], 1, t);
        }
        // Both residents are busy (count ~5): a prediction of one new expert cannot beat 5 * 1.5.
        assert!(a.plan_ahead(&[7], 4, 6).is_empty());
        assert!(a.is_resident(0) && a.is_resident(1));
        // A slot holding a predicted expert is never the victim.
        let mut b = ExpertSlots::with_policy(8, 2, legacy());
        let l = b.plan_ahead(&[0, 1, 4], 4, 1);
        assert!(l.is_empty(), "no slot is free of predicted experts: {l:?}");
    }

    #[test]
    fn early_margin_follows_measured_waste() {
        let mut c = MoeCache::with_policy(
            vec![Some((8, 2, 2))].into_iter(),
            SlotPolicy { early_margin: Some(0.1), ..gpu_only() },
        );
        let m0 = c.stats.early_margin;
        // 512 early copies, 10% used: wasteful, the margin must rise window by window.
        for _ in 0..4 {
            c.stats.pred_loads += 256;
            c.stats.pred_load_hits += 25;
            c.adapt_margin();
        }
        assert!(c.stats.early_margin > m0 + 0.15, "{m0} -> {}", c.stats.early_margin);
        let high = c.stats.early_margin;
        // Every copy used: it comes back down.
        for _ in 0..4 {
            c.stats.pred_loads += 256;
            c.stats.pred_load_hits += 256;
            c.adapt_margin();
        }
        assert!(c.stats.early_margin < high - 0.15, "{high} -> {}", c.stats.early_margin);
        assert!((0.0..=1.0).contains(&c.stats.early_margin));
        assert_eq!(c.layers[0].as_ref().unwrap().policy.early_margin, Some(c.stats.early_margin));
    }

    #[test]
    fn counts_decay_with_tokens() {
        let mut a = ExpertSlots::new(4, 1);
        a.plan(&[0; 8], 8, 1);
        let c0 = a.counts[0];
        a.plan(&[], 100, 2);
        assert!(a.counts[0] < c0 * 0.7, "100 tokens of decay must shrink counts: {c0} -> {}", a.counts[0]);
    }

    #[test]
    fn lead_stats_credit_the_longest_lead_and_clear() {
        let mut a = ExpertSlots::new(8, 2);
        a.note_lead(&[1, 2, 3], 1);
        a.note_lead(&[2, 3], 3);
        // Needed 2 (lead 3), 3 (lead 3), 5 (never staged).
        assert_eq!(a.take_lead_stats(&[2, 3, 5]), (2, 6));
        assert_eq!(a.take_lead_stats(&[2, 3, 5]), (0, 0), "marks are cleared once taken");
    }

    #[test]
    fn lookahead_skips_layers_without_a_split_arena() {
        // Layers: 0 dense, 1 split, 2 mamba/attention (no MoE), 3 fully resident MoE, 4 split, 5 split.
        let layers = vec![None, Some((8, 2, 2)), None, None, Some((8, 2, 2)), Some((8, 2, 2))];
        let c = MoeCache::new(layers.into_iter());
        let la = crate::expert_predict::params().lookahead;
        if la >= 2 {
            assert_eq!(&c.lookahead(1)[..2], &[(4, 1), (5, 2)], "leads count split layers, not il + 1");
        }
        assert!(c.lookahead(0).is_empty(), "layer 0 is not split");
        assert!(c.lookahead(5).is_empty(), "nothing after the last split layer");
    }
}
