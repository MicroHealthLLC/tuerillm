//! Continuous-batching scheduler with chunked prefill and per-tenant fairness.
//!
//! Every engine step gets a token budget (`max_batch_tokens`). Running sequences decode
//! first (latency of streams already in flight matters most), then partially prefilled
//! prompts continue, then new requests are admitted round-robin across tenants (API
//! keys), so one client with 500 queued requests can't starve everyone else. When KV
//! blocks run out mid-decode, the most recently admitted sequence is preempted
//! (recompute: its blocks are freed, and it goes back to the front of its queue with the
//! tokens it already produced, so the prefix cache usually restores most of it).

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use crate::kv::{BlockManager, KvError, SeqId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchedulePolicy {
    /// Per-tenant round-robin fairness (default).
    #[default]
    Fair,
    /// Strict first-come first-served across all tenants (`vLLM` default).
    Fcfs,
    /// Longest cached prefix match first (`SGLang` `--schedule-policy lpm`).
    Lpm,
}

impl SchedulePolicy {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "fcfs" | "fifo" => Self::Fcfs,
            "lpm" | "dfs-weight" | "prefix" => Self::Lpm,
            _ => Self::Fair,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SchedConfig {
    pub max_batch_tokens: usize,
    pub max_seqs: usize,
    /// Extra KV slots each decoding sequence needs per step for speculative tokens.
    pub spec_tokens: usize,
    /// Allow prefill chunks in the same step as active decodes (`SGLang` `--enable-mixed-chunk`).
    pub enable_mixed_chunk: bool,
    /// Queue admission ordering (`fair`, `fcfs`, `lpm`).
    pub policy: SchedulePolicy,
    /// `vLLM` `--long-prefill-token-threshold`: cap on one prompt's prefill slice per step while
    /// other sequences decode or wait. `0` = auto (`max_batch_tokens / 4`, clamped to `512..=2048`,
    /// only when `max_batch_tokens >= 1024`).
    pub long_prefill_token_threshold: usize,
}

impl Default for SchedConfig {
    fn default() -> Self {
        Self {
            max_batch_tokens: 8192,
            max_seqs: 256,
            spec_tokens: 0,
            enable_mixed_chunk: true,
            policy: SchedulePolicy::Fair,
            long_prefill_token_threshold: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct NewSeq {
    pub id: SeqId,
    pub tenant: Arc<str>,
    pub prompt: Vec<u32>,
    pub max_new_tokens: usize,
    pub prefix_cache_limit: Option<usize>,
    /// Prefix-cache partition ([`crate::kv::prefix_key`] of the request's loop count).
    pub prefix_key: u64,
}

#[derive(Debug)]
struct Running {
    id: SeqId,
    tenant: Arc<str>,
    tokens: Vec<u32>,
    prompt_len: usize,
    /// Tokens whose KV is computed.
    computed: usize,
    max_new_tokens: usize,
    admitted_at: u64,
    prefix_cache_limit: Option<usize>,
    prefix_key: u64,
    /// Hit `max_new_tokens` with a commit whose output is still in flight (async scheduling):
    /// never schedule it again; the engine finishes it when the output lands.
    exhausted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub seq: SeqId,
    pub start: usize,
    pub len: usize,
    /// True when this chunk finishes the prompt (logits are needed).
    pub last: bool,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Step {
    pub prefill: Vec<Chunk>,
    pub decode: Vec<SeqId>,
    pub preempted: Vec<SeqId>,
}

impl Step {
    pub fn is_empty(&self) -> bool {
        self.prefill.is_empty() && self.decode.is_empty()
    }
    pub fn n_tokens(&self) -> usize {
        self.prefill.iter().map(|c| c.len).sum::<usize>() + self.decode.len()
    }
}

pub struct Scheduler {
    cfg: SchedConfig,
    pub kv: BlockManager,
    queues: HashMap<Arc<str>, VecDeque<NewSeq>>,
    rr: VecDeque<Arc<str>>,
    running: Vec<Running>,
    clock: u64,
}

impl Scheduler {
    pub fn new(cfg: SchedConfig, kv: BlockManager) -> Self {
        Self { cfg, kv, queues: HashMap::new(), rr: VecDeque::new(), running: vec![], clock: 0 }
    }

    pub fn add(&mut self, s: NewSeq) {
        let q = self.queues.entry(s.tenant.clone()).or_default();
        if q.is_empty() && !self.rr.contains(&s.tenant) {
            self.rr.push_back(s.tenant.clone());
        }
        q.push_back(s);
    }

    pub fn waiting(&self) -> usize {
        self.queues.values().map(VecDeque::len).sum()
    }
    pub fn running(&self) -> usize {
        self.running.len()
    }
    pub fn has_work(&self) -> bool {
        !self.running.is_empty() || self.waiting() > 0
    }

    /// Remove a sequence (finished, cancelled, or client disconnected).
    pub fn finish(&mut self, id: SeqId) {
        self.running.retain(|r| r.id != id);
        for q in self.queues.values_mut() {
            q.retain(|s| s.id != id);
        }
        self.kv.free(id);
    }

    /// Record the KV for a prefill chunk as computed.
    pub fn prefill_done(&mut self, c: &Chunk) {
        if let Some(r) = self.running.iter_mut().find(|r| r.id == c.seq) {
            r.computed = r.computed.max(c.start + c.len);
        }
    }

    /// Record sampled tokens (1, or several with accepted speculation). Returns true if
    /// the sequence hit its max_new_tokens.
    pub fn commit(&mut self, id: SeqId, toks: &[u32]) -> Result<bool, KvError> {
        let r = self.running.iter_mut().find(|r| r.id == id).ok_or(KvError::UnknownSeq(id))?;
        if let Err(e) = self.kv.append(id, toks) {
            // The engine finishes the sequence; never schedule it again meanwhile.
            r.exhausted = true;
            return Err(e);
        }
        r.tokens.extend_from_slice(toks);
        r.computed = r.tokens.len() - 1; // newest token's KV is written on the next step
        let at_max = r.tokens.len() - r.prompt_len >= r.max_new_tokens;
        r.exhausted |= at_max;
        Ok(at_max)
    }

    /// Patch the token at `pos` of a running or requeued sequence (async scheduling commits a
    /// placeholder for the token still being produced on the GPU; vLLM V1
    /// `AsyncScheduler` `num_output_placeholders`, resolved in `update_from_output`).
    pub fn set_token(&mut self, id: SeqId, pos: usize, tok: u32) {
        if let Some(r) = self.running.iter_mut().find(|r| r.id == id) {
            if let Some(t) = r.tokens.get_mut(pos) {
                *t = tok;
            }
            let _ = self.kv.set_token(id, pos, tok);
            return;
        }
        for q in self.queues.values_mut() {
            if let Some(s) = q.iter_mut().find(|s| s.id == id) {
                if let Some(t) = s.prompt.get_mut(pos) {
                    *t = tok;
                }
                return;
            }
        }
    }

    /// Effective per-prompt prefill slice cap while other work is pending (see
    /// [`SchedConfig::long_prefill_token_threshold`]).
    fn long_prefill_cap(&self) -> usize {
        if self.cfg.long_prefill_token_threshold > 0 {
            self.cfg.long_prefill_token_threshold
        } else if self.cfg.max_batch_tokens >= 1024 {
            (self.cfg.max_batch_tokens / 4).clamp(512, 2048)
        } else {
            usize::MAX
        }
    }

    /// Synchronize KV blocks and running state after a batched `m = K + 1` speculative verification pass:
    /// `kv` had `draft` tentatively appended before `verify_draft`; this truncates rejected draft blocks
    /// back to `base_len` and commits the `accepted_and_next` tokens so `r.computed = r.tokens.len() - 1`.
    pub fn sync_after_spec(&mut self, id: SeqId, base_len: usize, accepted_and_next: &[u32]) -> Result<bool, KvError> {
        self.kv.truncate(id, base_len)?;
        self.commit(id, accepted_and_next)
    }

    pub fn schedule(&mut self) -> Step {
        let mut step = Step::default();
        let mut budget = self.cfg.max_batch_tokens;
        let slots = 1 + self.cfg.spec_tokens;

        // 1. Decodes, oldest first; preempt newest when KV is short.
        self.running.sort_by_key(|r| r.admitted_at);
        let mut i = 0;
        while i < self.running.len() {
            let r = &self.running[i];
            let decoding = r.computed + 1 >= r.tokens.len() && r.tokens.len() > r.prompt_len;
            if !decoding || r.exhausted {
                i += 1;
                continue;
            }
            if budget < slots {
                break;
            }
            let id = r.id;
            if self.kv.can_append(id, slots) {
                step.decode.push(id);
                budget -= slots;
                i += 1;
            } else {
                let victim = self.running.len() - 1;
                let v = self.running.remove(victim);
                self.kv.free(v.id);
                step.preempted.push(v.id);
                step.decode.retain(|&d| d != v.id);
                self.requeue_front(v);
                // Retry the same index (it may have been the victim).
            }
        }

        if !self.cfg.enable_mixed_chunk && !step.decode.is_empty() {
            return step;
        }

        // 2. Continue partially prefilled prompts.
        // Mirror vLLM `--long-prefill-token-threshold`: when other sequences are decoding
        // or waiting in the queue on a production batch budget (`>= 1024`), cap each long
        // prefill's slice to `max_batch_tokens / 4` (`512..=2048`) so waiting short prompts
        // are admitted in the VERY SAME step instead of starving behind a 30k+ prefill!
        let has_other_work = !step.decode.is_empty() || self.waiting() > 0 || self.running.len() > 1;
        let long_prefill_cap = if has_other_work { self.long_prefill_cap() } else { usize::MAX };

        for r in &self.running {
            if budget == 0 {
                break;
            }
            if r.tokens.len() == r.prompt_len && r.computed < r.prompt_len {
                let remaining = r.prompt_len - r.computed;
                let cap = if remaining > long_prefill_cap { long_prefill_cap } else { remaining };
                let len = cap.min(budget);
                step.prefill.push(Chunk { seq: r.id, start: r.computed, len, last: len == remaining });
                budget -= len;
            }
        }

        // 3. Admit new sequences (`fair` tenant round-robin, `fcfs` oldest arrival, or `lpm` longest cached prefix).
        // Never admit in a step that had to preempt: the freed blocks belong to the
        // sequences still decoding, otherwise we thrash.
        let admit_cap_len = self.long_prefill_cap();
        let admit_threshold = if self.cfg.long_prefill_token_threshold > 0 { admit_cap_len } else { 2048 };
        while step.preempted.is_empty() && budget > 0 && self.running.len() < self.cfg.max_seqs {
            let picked_tenant: Option<(Arc<str>, usize)> = match self.cfg.policy {
                SchedulePolicy::Fair => self.rr.pop_front().map(|t| (t, 0)),
                SchedulePolicy::Fcfs => self
                    .queues
                    .iter()
                    .filter_map(|(t, q)| q.front().map(|s| (s.id, t.clone())))
                    .min_by_key(|(id, _)| *id)
                    .map(|(_, t)| (t, 0)),
                SchedulePolicy::Lpm => {
                    type LpmPick = ((usize, std::cmp::Reverse<u64>), Arc<str>, usize);
                    let mut best: Option<LpmPick> = None;
                    for (t, q) in &self.queues {
                        for (idx, s) in q.iter().enumerate().take(8) {
                            let hit = self.kv.cached_prefix_len_keyed(&s.prompt, s.prefix_cache_limit, s.prefix_key);
                            let key = (hit, std::cmp::Reverse(s.id));
                            if best.as_ref().is_none_or(|b| key > b.0) {
                                best = Some((key, t.clone(), idx));
                            }
                        }
                    }
                    best.map(|(_, t, idx)| (t, idx))
                }
            };
            let Some((tenant, q_idx)) = picked_tenant else { break };
            let q = self.queues.get_mut(&tenant).unwrap();
            let Some(s) = q.get(q_idx) else {
                continue;
            };
            match self.kv.allocate_keyed(s.id, &s.prompt, s.prefix_cache_limit, s.prefix_key) {
                Ok(cached) => {
                    let s = q.remove(q_idx).unwrap();
                    if q.is_empty() {
                        self.rr.retain(|t| t != &tenant);
                    } else if self.cfg.policy == SchedulePolicy::Fair {
                        self.rr.push_back(tenant);
                    }
                    let remaining = s.prompt.len() - cached;
                    let has_peers =
                        !step.decode.is_empty() || !step.prefill.is_empty() || !q.is_empty() || !self.rr.is_empty();
                    let admit_cap = if has_peers && remaining > admit_threshold { admit_cap_len } else { remaining };
                    let len = admit_cap.min(budget);
                    step.prefill.push(Chunk { seq: s.id, start: cached, len, last: len == remaining });
                    budget -= len;
                    self.clock += 1;
                    self.running.push(Running {
                        id: s.id,
                        tenant: s.tenant,
                        prompt_len: s.prompt.len(),
                        tokens: s.prompt,
                        computed: cached,
                        max_new_tokens: s.max_new_tokens,
                        admitted_at: self.clock,
                        prefix_cache_limit: s.prefix_cache_limit,
                        prefix_key: s.prefix_key,
                        exhausted: false,
                    });
                }
                Err(_) => {
                    // No room: keep its turn, stop admitting this step.
                    if self.cfg.policy == SchedulePolicy::Fair {
                        self.rr.push_front(tenant);
                    }
                    break;
                }
            }
        }
        step
    }

    fn requeue_front(&mut self, r: Running) {
        let generated = r.tokens.len() - r.prompt_len;
        let s = NewSeq {
            id: r.id,
            tenant: r.tenant.clone(),
            prompt: r.tokens,
            max_new_tokens: r.max_new_tokens.saturating_sub(generated),
            prefix_cache_limit: r.prefix_cache_limit,
            prefix_key: r.prefix_key,
        };
        let q = self.queues.entry(r.tenant.clone()).or_default();
        q.push_front(s);
        if let Some(p) = self.rr.iter().position(|t| *t == r.tenant) {
            self.rr.remove(p);
        }
        self.rr.push_front(r.tenant);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sched(blocks: usize, budget: usize) -> Scheduler {
        Scheduler::new(
            SchedConfig { max_batch_tokens: budget, max_seqs: 64, spec_tokens: 0, ..Default::default() },
            BlockManager::new(blocks, 4, true),
        )
    }

    fn seq(id: u64, tenant: &str, n: usize) -> NewSeq {
        NewSeq {
            id,
            tenant: tenant.into(),
            prompt: (0..n as u32).map(|x| x + id as u32 * 1000).collect(),
            max_new_tokens: 4,
            prefix_cache_limit: None,
            prefix_key: 0,
        }
    }

    #[test]
    fn chunked_prefill_then_decode() {
        let mut s = sched(64, 8);
        s.add(seq(1, "a", 20));
        let st = s.schedule();
        assert_eq!(st.prefill, vec![Chunk { seq: 1, start: 0, len: 8, last: false }]);
        s.prefill_done(&st.prefill[0]);
        let st = s.schedule();
        assert_eq!(st.prefill[0], Chunk { seq: 1, start: 8, len: 8, last: false });
        s.prefill_done(&st.prefill[0]);
        let st = s.schedule();
        assert_eq!(st.prefill[0], Chunk { seq: 1, start: 16, len: 4, last: true });
        s.prefill_done(&st.prefill[0]);
        assert!(!s.commit(1, &[42]).unwrap());
        let st = s.schedule();
        assert_eq!(st.decode, vec![1]);
        assert!(st.prefill.is_empty());
    }

    #[test]
    fn tenants_are_round_robin() {
        let mut s = sched(256, 1000);
        for i in 0..5 {
            s.add(seq(i, "greedy", 4));
        }
        s.add(seq(100, "polite", 4));
        let st = s.schedule();
        let order: Vec<u64> = st.prefill.iter().map(|c| c.seq).collect();
        assert_eq!(order[..2], [0, 100], "second tenant gets the 2nd slot, not the 6th: {order:?}");
    }

    #[test]
    fn preempts_newest_when_kv_full() {
        // 4 blocks of 4 tokens; two 8-token prompts fill it exactly.
        let mut s = sched(4, 100);
        s.add(seq(1, "a", 7));
        s.add(seq(2, "b", 7));
        let st = s.schedule();
        for c in &st.prefill {
            s.prefill_done(c);
        }
        s.commit(1, &[1]).unwrap();
        s.commit(2, &[2]).unwrap();
        // Each now has 8 tokens in 2 blocks; the next decode needs a 3rd block each.
        let st = s.schedule();
        assert_eq!(st.preempted, vec![2]);
        assert_eq!(st.decode, vec![1]);
        assert_eq!(s.waiting(), 1);
    }

    /// vLLM V1 scheduler semantics: running decodes are scheduled first, then a long prompt's
    /// chunk fills the remaining token budget, all in ONE step (31 users keep decoding while a
    /// 10k-token prompt prefills).
    #[test]
    fn mixed_prefill_and_decode_respect_token_budget() {
        for threshold in [0usize, 128] {
            let mut s = Scheduler::new(
                SchedConfig {
                    max_batch_tokens: 512,
                    max_seqs: 64,
                    long_prefill_token_threshold: threshold,
                    ..Default::default()
                },
                BlockManager::new(8192, 4, false),
            );
            for i in 0..31 {
                s.add(NewSeq { max_new_tokens: 100, ..seq(i, "a", 4) });
            }
            let st = s.schedule();
            for c in &st.prefill {
                s.prefill_done(c);
                s.commit(c.seq, &[7]).unwrap();
            }
            s.add(seq(100, "b", 10_000));
            let mut prefilled = 0;
            for _ in 0..4 {
                let st = s.schedule();
                assert_eq!(st.decode.len(), 31, "every decoding user stays in the step");
                assert!(st.n_tokens() <= 512, "token budget exceeded: {}", st.n_tokens());
                assert_eq!(st.prefill.len(), 1);
                let want = if threshold > 0 { threshold } else { 512 - 31 };
                assert_eq!(st.prefill[0].len, want);
                assert_eq!(st.prefill[0].start, prefilled);
                prefilled += st.prefill[0].len;
                s.prefill_done(&st.prefill[0]);
                for &d in &st.decode {
                    s.commit(d, &[9]).unwrap();
                }
            }
        }
    }

    #[test]
    fn mixed_chunk_off_defers_prefill_while_decoding() {
        let mut s = Scheduler::new(
            SchedConfig { max_batch_tokens: 512, enable_mixed_chunk: false, ..Default::default() },
            BlockManager::new(1024, 4, false),
        );
        s.add(seq(1, "a", 4));
        let st = s.schedule();
        s.prefill_done(&st.prefill[0]);
        s.commit(1, &[5]).unwrap();
        s.add(seq(2, "a", 100));
        let st = s.schedule();
        assert_eq!(st.decode, vec![1]);
        assert!(st.prefill.is_empty());
    }

    /// Async scheduling commits a placeholder, then patches it; a sequence that reached its
    /// length budget on an in-flight commit is never scheduled again.
    #[test]
    fn placeholder_commit_patch_and_exhaustion() {
        let mut s = Scheduler::new(SchedConfig::default(), BlockManager::new(64, 4, true));
        let mut n = seq(1, "a", 3);
        n.max_new_tokens = 2;
        s.add(n);
        let st = s.schedule();
        s.prefill_done(&st.prefill[0]);
        assert!(!s.commit(1, &[u32::MAX]).unwrap());
        s.set_token(1, 3, 42);
        assert_eq!(s.running[0].tokens[3], 42);
        let st = s.schedule();
        assert_eq!(st.decode, vec![1]);
        assert!(s.commit(1, &[u32::MAX]).unwrap());
        let st = s.schedule();
        assert!(st.is_empty(), "exhausted sequence must not decode again: {st:?}");
        // The patched block hashes like a normally committed one.
        s.set_token(1, 4, 43);
        assert_eq!(s.kv.cached_prefix_len(&[1000, 1001, 1002, 42, 43], None), 4);
    }
}
