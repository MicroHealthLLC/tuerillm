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
}

impl Default for SlotPolicy {
    fn default() -> Self {
        Self { decay: DECAY, hyst: HYST, margin: MARGIN, early_margin: None }
    }
}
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
    pub fn consume_prediction(&mut self, needed: &[usize]) -> (u64, u64) {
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
    pub fn plan(&mut self, picks: &[usize], n_tokens: usize, tick: u64) -> Vec<(usize, usize)> {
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
        for e in missing {
            let Some(v) = self.victim(|s| self.last_use[s] < tick) else { break };
            if self.counts[e] <= self.counts[self.owner[v] as usize] * self.policy.hyst + self.policy.margin {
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
            ..Default::default()
        }
    }

    pub(crate) fn count_overlap(&mut self) {
        self.stats.overlapped += 1;
    }

    /// Next split layers after `il` worth predicting, as `(layer, lead in split layers)`.
    pub(crate) fn lookahead(&self, il: usize) -> Vec<(usize, usize)> {
        let Some(Some(o)) = self.ord_of.get(il) else { return Vec::new() };
        let la = crate::expert_predict::params().lookahead.min(MAX_LEAD);
        (1..=la).filter_map(|d| self.layer_of.get(o + d).map(|&l| (l, d))).collect()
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
    let MoeCache { layers, stats, predictor, ord_of, top_k, .. } = &mut *mc;
    let mut out = Ahead::none();
    let Some(pr) = predictor.as_ref() else { return out };
    let vram_lead = pr.params.vram_lead;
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
