//! The engine loop: one OS thread per model replica drives scheduler → backend →
//! sampler, while async HTTP handlers talk to it over channels. Keeping the hot loop on
//! a dedicated thread (not a tokio task) means GPU launches never wait behind HTTP work.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::Result;
use tokio::sync::{mpsc, oneshot};

use crate::device_sample::{sample_candidates, DeviceSampling};
use crate::grammar::GrammarConstraint;
use crate::kv::{BlockManager, SeqId};
use crate::ngram::propose_ngram;
use crate::overlap::{Overlap, SampleSpec, StepItem, StepJob, PLACEHOLDER};
use crate::sampler::{sample, Rng, Sampled, SamplingParams};
use crate::scheduler::{NewSeq, SchedConfig, SchedulePolicy, Scheduler};
use crate::suffix_drafter::SuffixDrafter;

const SUFFIX_DRAFTER_CAPACITY: usize = 1 << 16; // ~12 MB host RAM total, lazily allocated, zero VRAM

/// Single lazy, reusable zero-VRAM `SuffixDrafter` owned by the engine thread.
///
/// Resets cleanly via sparse touched-slot clear whenever the active `SeqId` changes so a single
/// small table serves all sequences without per-`SeqCtx` RAM multiplication.
struct SharedSuffixDrafter {
    enabled: bool,
    drafter: Option<SuffixDrafter>,
    active_seq: Option<SeqId>,
}

impl SharedSuffixDrafter {
    fn new(enabled: bool) -> Self {
        Self { enabled, drafter: None, active_seq: None }
    }

    fn draft(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize) -> Vec<u32> {
        if !self.enabled {
            return propose_ngram(tokens, max_draft);
        }
        let d = self.drafter.get_or_insert_with(|| SuffixDrafter::with_config(3, 32, SUFFIX_DRAFTER_CAPACITY));
        if self.active_seq != Some(seq) {
            d.reset();
            self.active_seq = Some(seq);
        }
        d.draft(tokens, max_draft)
    }

    fn observe(&mut self, seq: SeqId, proposed: usize, accepted: usize) {
        if !self.enabled || self.active_seq != Some(seq) {
            return;
        }
        if let Some(d) = self.drafter.as_mut() {
            d.observe(proposed, accepted);
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenRequest {
    pub tenant: Arc<str>,
    pub prompt: Vec<u32>,
    pub params: SamplingParams,
    pub max_tokens: usize,
    pub stop_token_ids: Vec<u32>,
    pub grammar: Option<GrammarConstraint>,
    pub vocab_pieces: Option<Arc<Vec<Vec<u8>>>>,
    pub special_mask: Option<Arc<Vec<bool>>>,
    /// Optional multimodal soft-token embedding overrides `(prompt_offset, flat_embeds)` where
    /// `flat_embeds` holds `n_soft * hidden` floats produced by `Backend::encode_image`.
    pub embed_overrides: Vec<(usize, Arc<Vec<f32>>)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Clone)]
pub enum GenEvent {
    Token { id: u32, logprob: f32, top: Vec<(u32, f32)> },
    Done { reason: FinishReason, prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize },
    Error(String),
}

/// One sequence's work in a forward pass.
#[derive(Debug, Clone)]
pub struct ForwardItem {
    pub seq: SeqId,
    /// Tokens to run (a prefill chunk, or the single newest token when decoding).
    pub tokens: Vec<u32>,
    /// Position of `tokens[0]` in the sequence.
    pub start_pos: usize,
    pub block_table: Vec<u32>,
    pub need_logits: bool,
    /// Multimodal soft-token embedding overrides relative to `tokens[0]` (`(offset_in_chunk, flat_embeds)`).
    pub embed_overrides: Vec<(usize, Arc<Vec<f32>>)>,
}

#[derive(Debug, Clone)]
pub enum StepLogits {
    Full(Vec<f32>),
    GreedyToken(u32),
}

/// One row of [`Backend::forward_step_sampled`]: plain logits, or the device sampling reduction
/// (`O(K)` floats instead of the full vocab; see [`crate::device_sample`]).
#[derive(Debug, Clone)]
pub enum StepOutput {
    Logits(StepLogits),
    Candidates(Box<crate::device_sample::SampleCandidates>),
}

/// What a loaded backend actually runs on (device, where the weights sit, which compute path),
/// published by the backend at load time and whenever it changes path, so `/v1/tuerillm/status`
/// and the TUI monitor show why a model is fast or slow. Keyed by model file name.
static ENGINE_REPORTS: std::sync::Mutex<Vec<(String, serde_json::Value)>> = std::sync::Mutex::new(Vec::new());

/// Publish (or replace) the engine report for `key`.
pub fn set_engine_report(key: &str, report: serde_json::Value) {
    if let Ok(mut g) = ENGINE_REPORTS.lock() {
        match g.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = report,
            None => g.push((key.to_owned(), report)),
        }
    }
}

/// Every published engine report, `{key: report}`.
pub fn engine_reports() -> serde_json::Value {
    let g = ENGINE_REPORTS.lock().map(|g| g.clone()).unwrap_or_default();
    serde_json::Value::Object(g.into_iter().collect())
}

/// Merge `fields` into the published report for `key` (no-op when none was published).
pub fn update_engine_report(key: &str, fields: serde_json::Value) {
    if let (Ok(mut g), serde_json::Value::Object(f)) = (ENGINE_REPORTS.lock(), fields) {
        if let Some((_, serde_json::Value::Object(r))) = g.iter_mut().find(|(k, _)| k == key) {
            r.extend(f);
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BackendInfo {
    pub num_kv_blocks: usize,
    pub block_size: usize,
    pub vocab: usize,
    pub max_context: usize,
}

/// A compute backend for one model replica. `forward` returns one logits row per item
/// with `need_logits`, in order.
pub trait Backend: Send {
    fn info(&self) -> BackendInfo;
    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>>;
    fn forward_step(&mut self, items: &[ForwardItem], _fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        Ok(self.forward(items)?.into_iter().map(StepLogits::Full).collect())
    }
    /// [`Backend::forward_step`] plus per-row device sampling requests (`sampling[i]` is `Some`
    /// for a row the host may sample from [`StepOutput::Candidates`]). A backend returns
    /// `Candidates` for such a row only when [`crate::device_sample::plan`] accepts them; any row
    /// may still come back as full logits. The default never uses the device sampler.
    fn forward_step_sampled(
        &mut self,
        items: &[ForwardItem],
        fast_greedy: &[bool],
        _sampling: &[Option<crate::device_sample::DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        Ok(self.forward_step(items, fast_greedy)?.into_iter().map(StepOutput::Logits).collect())
    }
    /// True when [`Backend::forward_step_sampled`] can return [`StepOutput::Candidates`]; the
    /// engine only draws device-noise seeds from request RNGs for such backends.
    fn device_sampling(&self) -> bool {
        false
    }
    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>>;
    /// Propose up to `max_draft` candidate future tokens using a model-native draft (`DFlash` / `MTP`).
    fn propose_draft(&mut self, _seq: SeqId, _tokens: &[u32], _max_draft: usize) -> Result<Vec<u32>> {
        Ok(vec![])
    }
    /// Propose candidate future tokens for several sequences in ONE batched pass (vLLM V1 batched
    /// EAGLE/MTP drafter). Each request is `(seq, tokens, max_draft)`; returns one draft vector
    /// per request in order. The default calls [`Backend::propose_draft`] per item.
    fn propose_draft_batch(&mut self, reqs: &[(SeqId, &[u32], usize)]) -> Result<Vec<Vec<u32>>> {
        reqs.iter().map(|&(seq, toks, max_d)| self.propose_draft(seq, toks, max_d)).collect()
    }
    /// Verify `tokens = [accepted_tok, cand_0, ..., cand_{K-1}]` starting at `start_pos` in ONE
    /// batched `m = K + 1` forward pass, returning all `K + 1` logit rows in order.
    fn verify_draft(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (i, &tok) in tokens.iter().enumerate() {
            let rows = self.forward(&[ForwardItem {
                seq,
                tokens: vec![tok],
                start_pos: start_pos + i,
                block_table: block_table.to_vec(),
                need_logits: true,
                embed_overrides: vec![],
            }])?;
            if let Some(r) = rows.into_iter().next() {
                out.push(r);
            }
        }
        Ok(out)
    }
    /// Fast greedy (`argmax` on GPU) batched `m = K + 1` speculative verification pass,
    /// returning `K + 1` greedy token IDs directly without copying `K + 1` full vocab rows DtoH.
    fn verify_draft_greedy(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<u32>> {
        let rows = self.verify_draft(seq, start_pos, tokens, block_table)?;
        Ok(rows
            .iter()
            .map(|r| {
                r.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i as u32).unwrap_or(0)
            })
            .collect())
    }
    /// Verify several sequences' drafts together. Each item carries `[accepted_tok, cand_0, ..]`
    /// at `start_pos`; returns one `StepLogits` per token of each item, in order (an item with no
    /// candidates is a plain decode step). `greedy` asks for `GreedyToken` rows where possible.
    /// The default runs the per-sequence verify; batched backends do it in one forward pass.
    fn verify_batch(&mut self, items: &[ForwardItem], greedy: bool) -> Result<Vec<Vec<StepLogits>>> {
        verify_each(self, items, greedy)
    }
    /// True when [`Backend::verify_batch`] runs all sequences in one forward pass; only then does
    /// the engine run batched speculative rounds at `B >= 2` (a per-sequence fallback would cost
    /// `B` passes where a plain batched decode costs one).
    fn batched_verify(&self) -> bool {
        false
    }
    /// Backend-measured cap on the decode batch that still runs speculative rounds (`None` = no
    /// opinion; the engine's `spec_max_batch` applies). The effective cap is the smaller of both.
    fn spec_max_batch_hint(&self) -> Option<usize> {
        None
    }
    /// True when [`Backend::forward_step`] accepts decode rows and prefill chunks in ONE call and
    /// runs them in one forward pass (vLLM V1 mixed batches: every step is a flat token batch).
    /// The engine then issues one `forward_step` per step instead of a decode pass followed by a
    /// prefill pass. Decode items come first, then prefill chunks; rows are returned in order.
    fn mixed_batch(&self) -> bool {
        false
    }
    /// Roll back backend-internal recurrent/cache state to `new_computed_len` after draft rejection.
    fn truncate_seq(&mut self, _seq: SeqId, _new_computed_len: usize) {}
    /// Encode a decoded RGB image `(width, height, rgb_bytes)` into `(n_soft_tokens, flat_embeds)`
    /// on the GPU vision tower (`mmproj`), or `Ok(None)` if this model has no vision tower.
    fn encode_image(&mut self, _width: usize, _height: usize, _rgb: &[u8]) -> Result<Option<(usize, Vec<f32>)>> {
        Ok(None)
    }
    /// Sequence classification / cross-encoder reranking scores `(label, prob_or_logit)` per input.
    fn classify(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<(String, f32)>>> {
        anyhow::bail!("model does not support sequence classification / reranking")
    }
    /// Speech-to-Text (`STT` / `Omni` audio input): transcribe or translate 16 kHz mono PCM samples.
    fn transcribe_audio(
        &mut self,
        _samples_16k: &[f32],
        _translate_to_en: bool,
        _language: Option<&str>,
    ) -> Result<String> {
        anyhow::bail!("model does not support speech-to-text transcription")
    }
    /// Text-to-Speech (`TTS` / `Omni` talker): returns `(sample_rate_hz, mono_f32_samples)`.
    fn synthesize_speech(&mut self, _text: &str, _voice: &str, _speed: f32) -> Result<(u32, Vec<f32>)> {
        anyhow::bail!("model does not support text-to-speech synthesis")
    }
    /// Music generation (`MusicGen` / `ACE-Step` / `Stable Audio`): returns `(sample_rate_hz, interleaved_stereo_f32)`.
    fn generate_music(&mut self, _prompt: &str, _duration_secs: f32, _bpm: f32) -> Result<(u32, Vec<f32>)> {
        anyhow::bail!("model does not support music generation")
    }
    /// Video generation (`Wan 2.1` / `LTX-Video` / `CogVideoX` / `HunyuanVideo`): returns RIFF `AVI` bytes.
    fn generate_video(
        &mut self,
        _prompt: &str,
        _width: u32,
        _height: u32,
        _fps: u32,
        _num_frames: u32,
    ) -> Result<Vec<u8>> {
        anyhow::bail!("model does not support video generation")
    }
    /// Called when a sequence ends so per-sequence state (linear-attention state) can go.
    fn release(&mut self, _seq: SeqId) {}
    /// Set the recurrent loop count (`1..=4`) of a looped model for `seq`, before its first forward.
    /// Ignored by models without loops and once the sequence has started.
    fn set_seq_loops(&mut self, _seq: SeqId, _loops: u32) {}
}

type EncodedImageReply = Result<Option<(usize, Vec<f32>)>>;
type ClassifyReply = Result<Vec<Vec<(String, f32)>>>;
type AudioSamplesReply = Result<(u32, Vec<f32>)>;

enum Cmd {
    Generate(GenRequest, mpsc::UnboundedSender<GenEvent>),
    Embed(Vec<Vec<u32>>, oneshot::Sender<Result<Vec<Vec<f32>>>>),
    EncodeImage(usize, usize, Vec<u8>, oneshot::Sender<EncodedImageReply>),
    Classify(Vec<Vec<u32>>, oneshot::Sender<ClassifyReply>),
    Transcribe(Vec<f32>, bool, Option<String>, oneshot::Sender<Result<String>>),
    SynthesizeSpeech(String, String, f32, oneshot::Sender<AudioSamplesReply>),
    GenerateMusic(String, f32, f32, oneshot::Sender<AudioSamplesReply>),
    GenerateVideo(String, u32, u32, u32, u32, oneshot::Sender<Result<Vec<u8>>>),
}

#[derive(Clone)]
pub struct EngineHandle {
    tx: std::sync::mpsc::Sender<Cmd>,
    pub stats: Arc<EngineStats>,
    pub info: BackendInfo,
}

#[derive(Default, Debug)]
pub struct EngineStats {
    pub running: AtomicU64,
    pub waiting: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub generated_tokens: AtomicU64,
    pub cached_prompt_tokens: AtomicU64,
    pub preemptions: AtomicU64,
    pub steps: AtomicU64,
    pub kv_usage_permille: AtomicU64,
    /// Speculative tokens proposed by the drafter and how many the target accepted.
    pub spec_drafted: AtomicU64,
    pub spec_accepted: AtomicU64,
    /// Per-sequence speculative rounds scored (mean accepted length = `1 + spec_accepted / spec_rounds`).
    pub spec_rounds: AtomicU64,
    /// Cumulative wall time spent proposing drafts and verifying drafts (microseconds).
    pub spec_draft_us: AtomicU64,
    pub spec_verify_us: AtomicU64,
    /// Async (overlap) scheduling: pipelined steps, steps whose successor was already queued
    /// when they finished, and total host gap between pipelined forwards (microseconds).
    pub async_steps: AtomicU64,
    pub overlap_steps: AtomicU64,
    pub gpu_gap_us: AtomicU64,
}

impl EngineHandle {
    pub fn generate(&self, req: GenRequest) -> mpsc::UnboundedReceiver<GenEvent> {
        let (tx, rx) = mpsc::unbounded_channel();
        if self.tx.send(Cmd::Generate(req, tx.clone())).is_err() {
            let _ = tx.send(GenEvent::Error("engine stopped".into()));
        }
        rx
    }
    pub async fn embed(&self, inputs: Vec<Vec<u32>>) -> Result<Vec<Vec<f32>>> {
        let (tx, rx) = oneshot::channel();
        self.tx.send(Cmd::Embed(inputs, tx)).map_err(|_| anyhow::anyhow!("engine stopped"))?;
        rx.await?
    }
    pub async fn encode_image(&self, width: usize, height: usize, rgb: Vec<u8>) -> Result<Option<(usize, Vec<f32>)>> {
        let (tx, rx) = oneshot::channel();
        self.tx.send(Cmd::EncodeImage(width, height, rgb, tx)).map_err(|_| anyhow::anyhow!("engine stopped"))?;
        rx.await?
    }
    pub async fn classify(&self, inputs: Vec<Vec<u32>>) -> Result<Vec<Vec<(String, f32)>>> {
        let (tx, rx) = oneshot::channel();
        self.tx.send(Cmd::Classify(inputs, tx)).map_err(|_| anyhow::anyhow!("engine stopped"))?;
        rx.await?
    }
    pub async fn transcribe_audio(
        &self,
        samples_16k: Vec<f32>,
        translate_to_en: bool,
        language: Option<String>,
    ) -> Result<String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Cmd::Transcribe(samples_16k, translate_to_en, language, tx))
            .map_err(|_| anyhow::anyhow!("engine stopped"))?;
        rx.await?
    }
    pub async fn synthesize_speech(&self, text: String, voice: String, speed: f32) -> Result<(u32, Vec<f32>)> {
        let (tx, rx) = oneshot::channel();
        self.tx.send(Cmd::SynthesizeSpeech(text, voice, speed, tx)).map_err(|_| anyhow::anyhow!("engine stopped"))?;
        rx.await?
    }
    pub async fn generate_music(&self, prompt: String, duration_secs: f32, bpm: f32) -> Result<(u32, Vec<f32>)> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Cmd::GenerateMusic(prompt, duration_secs, bpm, tx))
            .map_err(|_| anyhow::anyhow!("engine stopped"))?;
        rx.await?
    }
    pub async fn generate_video(
        &self,
        prompt: String,
        width: u32,
        height: u32,
        fps: u32,
        num_frames: u32,
    ) -> Result<Vec<u8>> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Cmd::GenerateVideo(prompt, width, height, fps, num_frames, tx))
            .map_err(|_| anyhow::anyhow!("engine stopped"))?;
        rx.await?
    }
}

/// Per-sequence fallback for [`Backend::verify_batch`]: one `verify_draft` pass per item.
pub fn verify_each<B: Backend + ?Sized>(
    b: &mut B,
    items: &[ForwardItem],
    greedy: bool,
) -> Result<Vec<Vec<StepLogits>>> {
    items
        .iter()
        .map(|it| {
            Ok(if greedy {
                b.verify_draft_greedy(it.seq, it.start_pos, &it.tokens, &it.block_table)?
                    .into_iter()
                    .map(StepLogits::GreedyToken)
                    .collect()
            } else {
                b.verify_draft(it.seq, it.start_pos, &it.tokens, &it.block_table)?
                    .into_iter()
                    .map(StepLogits::Full)
                    .collect()
            })
        })
        .collect()
}

struct SeqCtx {
    tokens: Vec<u32>,
    prompt_len: usize,
    req: GenRequest,
    tx: mpsc::UnboundedSender<GenEvent>,
    rng: Rng,
    cached: usize,
    grammar: Option<GrammarConstraint>,
    /// Adaptive draft length (LocalMaxxer-style): grows while drafts are fully accepted,
    /// shrinks toward the accepted prefix when they are not, so low-acceptance requests
    /// don't pay for long verifies.
    spec_k: usize,
    /// Async scheduling: outputs of this sequence still on the GPU (placeholders committed).
    pending: usize,
    /// Async scheduling: the GPU worker currently owns this sequence's RNG.
    rng_in_worker: bool,
    /// Async scheduling: the in-flight output is the last one (length budget or KV exhausted).
    finish_pending: bool,
    sample_params: Arc<SamplingParams>,
    /// `set_seq_loops` was sent for the current admission (reset on preemption: the backend released the sequence).
    loops_sent: bool,
}

/// A pipelined step submitted to the GPU worker whose outputs are not yet processed.
struct InFlight {
    /// `(seq, token position of its placeholder)` for every sequence producing a token.
    producing: Vec<(SeqId, usize)>,
    dec_ids: Vec<SeqId>,
    pre_ids: Vec<SeqId>,
}

fn fast_greedy(c: &SeqCtx) -> bool {
    c.grammar.is_none()
        && (c.req.params.temperature <= 1e-5 || c.req.params.top_k == 1)
        && !c.req.params.logprobs
        && c.req.params.top_logprobs == 0
        && c.req.params.presence_penalty == 0.0
        && c.req.params.frequency_penalty == 0.0
        && c.req.params.repetition_penalty == 1.0
        && c.req.params.logit_bias.is_empty()
}

fn uses_penalties(p: &SamplingParams) -> bool {
    p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 || p.repetition_penalty != 1.0
}

fn finish_seq(
    id: SeqId,
    reason: FinishReason,
    seqs: &mut HashMap<SeqId, SeqCtx>,
    sched: &mut Scheduler,
    backend: &mut dyn Backend,
    st: &EngineStats,
) {
    if let Some(c) = seqs.remove(&id) {
        let _ = c.tx.send(GenEvent::Done {
            reason,
            prompt_tokens: c.prompt_len,
            completion_tokens: c.tokens.len() - c.prompt_len,
            cached_tokens: c.cached,
        });
        st.cached_prompt_tokens.fetch_add(c.cached as u64, Ordering::Relaxed);
    }
    sched.finish(id);
    backend.release(id);
}

fn fail_seqs(
    ids: &[SeqId],
    e: &anyhow::Error,
    seqs: &mut HashMap<SeqId, SeqCtx>,
    sched: &mut Scheduler,
    backend: &mut dyn Backend,
) {
    tracing::error!("forward failed: {e:#}");
    for &id in ids {
        if let Some(c) = seqs.remove(&id) {
            let _ = c.tx.send(GenEvent::Error(format!("inference error: {e}")));
        }
        sched.finish(id);
        backend.release(id);
    }
    exit_on_sticky_device_error("forward", e);
}

/// Process the outputs of a pipelined step: patch placeholders, stream tokens, stop-check and
/// finish sequences (vLLM V1 `update_from_output` for an async step).
fn complete_step(
    inf: InFlight,
    ov: &Overlap,
    seqs: &mut HashMap<SeqId, SeqCtx>,
    sched: &mut Scheduler,
    backend: &mut dyn Backend,
    st: &EngineStats,
) {
    let out = ov.recv();
    st.steps.fetch_add(1, Ordering::Relaxed);
    let mut emitted = Vec::with_capacity(inf.producing.len());
    for (res, ids) in [(out.decode, &inf.dec_ids), (out.prefill, &inf.pre_ids)] {
        match res {
            Ok(v) => emitted.extend(v),
            Err(e) => fail_seqs(ids, &e, seqs, sched, backend),
        }
    }
    let pos: HashMap<SeqId, usize> = inf.producing.iter().copied().collect();
    for (id, s) in emitted {
        let Some(c) = seqs.get_mut(&id) else { continue };
        if let Some(&p) = pos.get(&id) {
            sched.set_token(id, p, s.token);
        }
        c.pending = c.pending.saturating_sub(1);
        let _ = c.tx.send(GenEvent::Token { id: s.token, logprob: s.logprob, top: s.top });
        c.tokens.push(s.token);
        st.generated_tokens.fetch_add(1, Ordering::Relaxed);
        let stop = c.req.stop_token_ids.contains(&s.token);
        let generated = c.tokens.len() - c.prompt_len;
        if stop || (c.finish_pending && c.pending == 0) || generated >= c.req.max_tokens {
            let reason = if stop { FinishReason::Stop } else { FinishReason::Length };
            finish_seq(id, reason, seqs, sched, backend, st);
        }
    }
}

enum SpecRound {
    /// Every sequence went without a draft; nothing was appended or run.
    NoDrafts,
    /// The verify pass failed; draft KV was rolled back.
    Failed,
    Ran,
}

/// One batched speculative round over `ids` (vLLM V1 batched spec decode): draft for every
/// sequence (per-request `num_spec_tokens` = its adaptive `spec_k`), verify all drafts in ONE
/// `verify_batch` pass (rows = sum of `K_i + 1`; a sequence without a draft rides along as a
/// plain decode row), then accept/reject each row with sample-and-compare, which is vLLM's
/// rejection sampler for a deterministic (one-hot) draft (see [`crate::spec`]). Lossless at
/// any temperature.
#[allow(clippy::too_many_arguments)]
fn spec_round(
    ids: &[SeqId],
    seqs: &mut HashMap<SeqId, SeqCtx>,
    sched: &mut Scheduler,
    backend: &mut dyn Backend,
    st: &EngineStats,
    opts: &EngineOptions,
    max_spec_cfg: usize,
    suffix_drafter: &mut SharedSuffixDrafter,
) -> SpecRound {
    // Keep the pass inside one `m <= 64` batch.
    let per_seq_cap = (64 / ids.len().max(1)).saturating_sub(1).max(1);
    let mut items = Vec::with_capacity(ids.len());
    let mut drafts: Vec<Vec<u32>> = Vec::with_capacity(ids.len());
    let mut used_suffix: Vec<bool> = Vec::with_capacity(ids.len());
    let mut greedy = true;

    // Collect per-sequence draft budgets and issue ONE batched `propose_draft_batch` call across
    // all active sequences (instead of `B` serial MTP chains).
    let mut active: Vec<(SeqId, usize)> = Vec::with_capacity(ids.len());
    for &id in ids {
        let Some(c) = seqs.get(&id) else { continue };
        let generated = c.tokens.len() - c.prompt_len;
        let rem = c.req.max_tokens.saturating_sub(generated).min(c.spec_k.max(1)).min(per_seq_cap);
        active.push((id, if !c.tx.is_closed() { rem } else { 0 }));
    }
    let mut model_drafts: Vec<Vec<u32>> = vec![Vec::new(); active.len()];
    if opts.model_spec_tokens > 0 {
        let mut req_indices = Vec::with_capacity(active.len());
        let mut batch_reqs: Vec<(SeqId, &[u32], usize)> = Vec::with_capacity(active.len());
        for (idx, &(id, rem)) in active.iter().enumerate() {
            if rem > 0 {
                if let Some(c) = seqs.get(&id) {
                    req_indices.push(idx);
                    batch_reqs.push((id, c.tokens.as_slice(), opts.model_spec_tokens.min(rem)));
                }
            }
        }
        if !batch_reqs.is_empty() {
            let t_d = std::time::Instant::now();
            if let Ok(got) = backend.propose_draft_batch(&batch_reqs) {
                for (idx, d) in req_indices.into_iter().zip(got) {
                    model_drafts[idx] = d;
                }
            }
            st.spec_draft_us.fetch_add(t_d.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }

    for ((id, rem), mut draft) in active.into_iter().zip(model_drafts) {
        let Some(c) = seqs.get_mut(&id) else { continue };
        let mut from_suffix = false;
        if rem > 0 && draft.is_empty() && opts.ngram_spec_tokens > 0 && c.grammar.is_none() {
            draft = suffix_drafter.draft(id, &c.tokens, opts.ngram_spec_tokens.min(rem));
            from_suffix = !draft.is_empty();
        }
        if !draft.is_empty() && (!sched.kv.can_append(id, draft.len()) || sched.kv.append(id, &draft).is_err()) {
            draft.clear();
            from_suffix = false;
        }
        let mut toks = Vec::with_capacity(1 + draft.len());
        toks.push(*c.tokens.last().unwrap());
        toks.extend_from_slice(&draft);
        greedy &= fast_greedy(c);
        items.push(ForwardItem {
            seq: id,
            tokens: toks,
            start_pos: c.tokens.len() - 1,
            block_table: sched.kv.block_table(id).unwrap_or(&[]).to_vec(),
            need_logits: true,
            embed_overrides: vec![],
        });
        drafts.push(draft);
        used_suffix.push(from_suffix);
    }
    if drafts.iter().all(|d| d.is_empty()) {
        return SpecRound::NoDrafts;
    }
    let t_v = std::time::Instant::now();
    let rows = match backend.verify_batch(&items, greedy) {
        Ok(r) if r.len() == items.len() && r.iter().zip(&items).all(|(r, it)| r.len() == it.tokens.len()) => r,
        other => {
            st.spec_verify_us.fetch_add(t_v.elapsed().as_micros() as u64, Ordering::Relaxed);
            if let Err(e) = &other {
                tracing::warn!("batched verify failed: {e:#}");
                exit_on_sticky_device_error("verify_batch", e);
            }
            for it in &items {
                let base_len = it.start_pos + 1;
                let _ = sched.kv.truncate(it.seq, base_len);
                backend.truncate_seq(it.seq, base_len - 1);
            }
            return SpecRound::Failed;
        }
    };
    st.spec_verify_us.fetch_add(t_v.elapsed().as_micros() as u64, Ordering::Relaxed);
    st.steps.fetch_add(1, Ordering::Relaxed);
    for (((it, draft), from_suffix), item_rows) in items.iter().zip(&drafts).zip(&used_suffix).zip(rows) {
        let Some(c) = seqs.get_mut(&it.seq) else { continue };
        let base_len = it.start_pos + 1;
        let mut emitted = Vec::with_capacity(draft.len() + 1);
        let mut all_matched = true;
        let mut item_rows = item_rows.into_iter();
        let take = |c: &mut SeqCtx, row: StepLogits| -> Sampled {
            match row {
                StepLogits::GreedyToken(t) => Sampled { token: t, logprob: 0.0, top: vec![] },
                StepLogits::Full(mut r) => {
                    let hist = &c.tokens[c.prompt_len..];
                    sample(&mut r, &c.req.params, hist, &mut c.rng)
                }
            }
        };
        for &cand in draft {
            let vs = take(c, item_rows.next().unwrap());
            let _ = c.tx.send(GenEvent::Token { id: vs.token, logprob: vs.logprob, top: vs.top });
            c.tokens.push(vs.token);
            emitted.push(vs.token);
            st.generated_tokens.fetch_add(1, Ordering::Relaxed);
            let hit_stop = c.req.stop_token_ids.contains(&vs.token);
            let hit_budget = (c.tokens.len() - c.prompt_len) >= c.req.max_tokens;
            if vs.token != cand || hit_stop || hit_budget {
                all_matched = false;
                break;
            }
        }
        if all_matched && (c.tokens.len() - c.prompt_len) < c.req.max_tokens && sched.kv.can_append(it.seq, 1) {
            let bonus = take(c, item_rows.next().unwrap());
            let _ = c.tx.send(GenEvent::Token { id: bonus.token, logprob: bonus.logprob, top: bonus.top });
            c.tokens.push(bonus.token);
            emitted.push(bonus.token);
            st.generated_tokens.fetch_add(1, Ordering::Relaxed);
        }
        let at_max = sched.sync_after_spec(it.seq, base_len, &emitted).unwrap_or(true);
        if !draft.is_empty() {
            let accepted = if all_matched { draft.len() } else { emitted.len().saturating_sub(1) };
            if *from_suffix {
                suffix_drafter.observe(it.seq, draft.len(), accepted);
            }
            c.spec_k = if opts.fixed_spec_block {
                max_spec_cfg
            } else {
                next_spec_k(c.spec_k, draft.len(), accepted, max_spec_cfg)
            };
            st.spec_drafted.fetch_add(draft.len() as u64, Ordering::Relaxed);
            st.spec_accepted.fetch_add(accepted as u64, Ordering::Relaxed);
            st.spec_rounds.fetch_add(1, Ordering::Relaxed);
        }
        backend.truncate_seq(it.seq, c.tokens.len() - 1);
        let generated = c.tokens.len() - c.prompt_len;
        let stop = c.tokens.last().is_some_and(|t| c.req.stop_token_ids.contains(t));
        if stop || at_max || generated >= c.req.max_tokens {
            let reason = if stop { FinishReason::Stop } else { FinishReason::Length };
            finish_seq(it.seq, reason, seqs, sched, backend, st);
        }
    }
    SpecRound::Ran
}

#[derive(Debug, Clone, Copy)]
pub struct EngineOptions {
    pub max_batch_tokens: usize,
    pub max_seqs: usize,
    pub prefix_cache: bool,
    /// Zero-VRAM prompt-lookup n-gram speculative draft tokens (`0` = disabled).
    pub ngram_spec_tokens: usize,
    /// Model-native (`DFlash` EAGLE-3 / `MTP`) speculative draft tokens (`0` = disabled).
    pub model_spec_tokens: usize,
    /// Largest concurrent decode batch size that runs speculative rounds (`0` = single-stream only).
    pub spec_max_batch: usize,
    /// Allow chunked prefill alongside active decodes (`SGLang` `--enable-mixed-chunk`).
    pub enable_mixed_chunk: bool,
    /// Queue admission policy (`fair`, `fcfs`, `lpm`).
    pub schedule_policy: SchedulePolicy,
    /// Preserve full `spec_tokens` block size on block-diffusion drafters (`DFlash2`).
    pub fixed_spec_block: bool,
    /// Overlap scheduling (vLLM `--async-scheduling`, SGLang overlap scheduler): prepare and
    /// schedule step `N+1` while the GPU runs step `N`. Env override `TLLM_ASYNC_SCHED=0|1`.
    pub async_scheduling: bool,
    /// Run batched speculative decoding inside the regular scheduler step (vLLM V1): decoders
    /// verify their drafts in place of the plain decode pass, prefill chunks run in the same
    /// step, and no extra plain pass precedes the spec round. Env override `TLLM_SPEC_IN_STEP=0|1`.
    pub spec_in_step: bool,
    /// vLLM `--long-prefill-token-threshold` (`0` = auto).
    pub long_prefill_token_threshold: usize,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            max_batch_tokens: 8192,
            max_seqs: 256,
            prefix_cache: false,
            ngram_spec_tokens: 0,
            model_spec_tokens: 0,
            spec_max_batch: 8,
            enable_mixed_chunk: true,
            schedule_policy: SchedulePolicy::Fair,
            fixed_spec_block: false,
            async_scheduling: false,
            spec_in_step: false,
            long_prefill_token_threshold: 0,
        }
    }
}

/// `TLLM_STEP_PROFILE=N`: every N engine steps, log where the step time went (decode forward,
/// prefill forward, host sampling + emit) so serving bottlenecks are measured, not guessed.
#[derive(Default)]
struct StepProfile {
    steps: u64,
    dec_steps: u64,
    dec_seqs: u64,
    dec_ms: f64,
    pre_steps: u64,
    pre_tok: u64,
    pre_ms: f64,
    sampled: u64,
    emit_ms: f64,
    /// Chained speculative rounds run after the step's emit (B = 1 loop and batched rounds);
    /// timed inside the emit window but reported apart so `emit+sample` is host sampling only.
    spec_ms: f64,
    /// Host time scheduling and building the step's inputs (on the critical path when sync).
    sched_ms: f64,
    wall: Option<std::time::Instant>,
}

impl StepProfile {
    fn add(&mut self, n_dec: usize, dec_ms: f64, n_pre_tok: usize, pre_ms: f64, sampled: usize, emit_ms: f64) {
        self.wall.get_or_insert_with(std::time::Instant::now);
        self.steps += 1;
        if n_dec > 0 {
            self.dec_steps += 1;
            self.dec_seqs += n_dec as u64;
            self.dec_ms += dec_ms;
        }
        if n_pre_tok > 0 {
            self.pre_steps += 1;
            self.pre_tok += n_pre_tok as u64;
            self.pre_ms += pre_ms;
        }
        self.sampled += sampled as u64;
        self.emit_ms += emit_ms;
    }

    fn report_and_reset(&mut self) {
        let wall = self.wall.map(|w| w.elapsed().as_secs_f64() * 1e3).unwrap_or(0.0);
        let d = self.dec_steps.max(1) as f64;
        let p = self.pre_steps.max(1) as f64;
        tracing::info!(
            "step-profile: {} steps in {:.0} ms | decode {} steps avg B={:.1} {:.2} ms/step ({:.0} tok/s) | prefill {} steps {:.0} tok/step {:.2} ms/step ({:.0} tok/s) | emit+sample {:.2} ms/step ({} sampled) | spec rounds {:.2} ms/step | schedule+prepare {:.3} ms/step",
            self.steps,
            wall,
            self.dec_steps,
            self.dec_seqs as f64 / d,
            self.dec_ms / d,
            self.dec_seqs as f64 / (self.dec_ms / 1e3).max(1e-9),
            self.pre_steps,
            self.pre_tok as f64 / p,
            self.pre_ms / p,
            self.pre_tok as f64 / (self.pre_ms / 1e3).max(1e-9),
            (self.emit_ms - self.spec_ms).max(0.0) / self.steps.max(1) as f64,
            self.sampled,
            self.spec_ms / self.steps.max(1) as f64,
            self.sched_ms / self.steps.max(1) as f64,
        );
        *self = StepProfile::default();
    }
}

/// Next adaptive draft length: double after a fully accepted draft, otherwise fall back to
/// one past the accepted prefix (the cheapest verify that would still have caught it).
fn next_spec_k(k: usize, drafted: usize, accepted: usize, max_k: usize) -> usize {
    let next = if accepted >= drafted { (k.max(1) * 2).min(max_k) } else { (accepted + 1).max(1) };
    next.clamp(1, max_k.max(1))
}

/// A device error that leaves the CUDA context unusable (every later launch fails with the same
/// error). Serving on would turn the pod into a black hole that still passes `/readyz`, so the
/// engine exits the process and lets the supervisor (Kubernetes) restart it on a fresh context.
pub fn is_sticky_device_error(msg: &str) -> bool {
    const STICKY: [&str; 8] = [
        "CUDA_ERROR_ILLEGAL_ADDRESS",
        "CUDA_ERROR_LAUNCH_FAILED",
        "CUDA_ERROR_ILLEGAL_INSTRUCTION",
        "CUDA_ERROR_MISALIGNED_ADDRESS",
        "CUDA_ERROR_INVALID_ADDRESS_SPACE",
        "CUDA_ERROR_INVALID_PC",
        "CUDA_ERROR_HARDWARE_STACK_ERROR",
        "CUDA_ERROR_ECC_UNCORRECTABLE",
    ];
    STICKY.iter().any(|s| msg.contains(s))
}

fn exit_on_sticky_device_error(what: &str, e: &anyhow::Error) {
    let msg = format!("{e:#}");
    if is_sticky_device_error(&msg) {
        tracing::error!(
            "{what}: unrecoverable device error ({msg}); exiting so the supervisor restarts on a fresh CUDA context"
        );
        // Give the log line and in-flight error events a moment to flush.
        std::thread::sleep(std::time::Duration::from_millis(200));
        std::process::exit(70);
    }
}

/// Start the engine thread for a backend.
pub fn spawn(backend: Box<dyn Backend>, opts: EngineOptions, name: &str) -> EngineHandle {
    spawn_inner(backend, opts, name, None)
}

fn spawn_inner(
    backend: Box<dyn Backend>,
    opts: EngineOptions,
    name: &str,
    suffix_draft_override: Option<bool>,
) -> EngineHandle {
    let info = backend.info();
    let name_owned = name.to_string();
    let (tx, rx) = std::sync::mpsc::channel::<Cmd>();
    let stats = Arc::new(EngineStats::default());
    let st = stats.clone();
    std::thread::Builder::new()
        .name(format!("tllm-engine-{name}"))
        .spawn(move || {
            let max_spec_cfg = opts.ngram_spec_tokens.max(opts.model_spec_tokens);
            // `TLLM_SPEC_MAX_BATCH` overrides `opts.spec_max_batch`: largest decode batch that runs
            // batched speculative rounds; above it the batch is compute-heavy enough that plain decode wins.
            let spec_max_batch: usize =
                std::env::var("TLLM_SPEC_MAX_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(opts.spec_max_batch);
            let env_flag = |k: &str, d: bool| -> bool {
                std::env::var(k).ok().map_or(d, |v| matches!(v.trim(), "1" | "true" | "on" | "yes"))
            };
            let suffix_draft_enabled = suffix_draft_override
                .unwrap_or_else(|| std::env::var("TLLM_SUFFIX_DRAFT").ok().is_none_or(|v| v.trim() != "0"));
            let mut suffix_drafter = SharedSuffixDrafter::new(suffix_draft_enabled);
            let mut opts = opts;
            opts.async_scheduling = env_flag("TLLM_ASYNC_SCHED", opts.async_scheduling);
            opts.spec_in_step = env_flag("TLLM_SPEC_IN_STEP", opts.spec_in_step);
            // Overlap scheduling moves the backend onto a GPU-worker thread; the engine thread
            // talks to it through a FIFO proxy (see `overlap.rs`).
            let (overlap, mut backend): (Option<Overlap>, Box<dyn Backend>) = if opts.async_scheduling {
                let (ov, proxy) = Overlap::spawn(backend, &name_owned);
                (Some(ov), Box::new(proxy))
            } else {
                (None, backend)
            };
            let backend_batched_verify = max_spec_cfg > 0 && backend.batched_verify();
            let spec_max_batch = match (std::env::var("TLLM_SPEC_MAX_BATCH").is_ok(), backend.spec_max_batch_hint()) {
                (false, Some(h)) => spec_max_batch.min(h),
                _ => spec_max_batch,
            };
            let backend_mixed = backend.mixed_batch();
            let backend_device_sampling = backend.device_sampling();
            tracing::info!(
                "engine {name_owned}: async_scheduling={} spec_in_step={} mixed_forward={} max_batch_tokens={} max_seqs={}",
                opts.async_scheduling,
                opts.spec_in_step,
                backend_mixed,
                opts.max_batch_tokens,
                opts.max_seqs
            );
            let kv = BlockManager::new(info.num_kv_blocks, info.block_size, opts.prefix_cache);
            let mut sched = Scheduler::new(
                SchedConfig {
                    max_batch_tokens: opts.max_batch_tokens,
                    max_seqs: opts.max_seqs,
                    spec_tokens: max_spec_cfg,
                    enable_mixed_chunk: opts.enable_mixed_chunk,
                    policy: opts.schedule_policy,
                    long_prefill_token_threshold: opts.long_prefill_token_threshold,
                },
                kv,
            );
            let mut in_flight: Option<InFlight> = None;
            let mut seqs: HashMap<SeqId, SeqCtx> = HashMap::new();
            let next_id = AtomicU64::new(1);
            let mut pending_cmd: Option<Cmd> = None;
            let prof_every: u64 = std::env::var("TLLM_STEP_PROFILE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            let mut prof = StepProfile::default();
            loop {
                // Block only when idle.
                let first = if let Some(c) = pending_cmd.take() {
                    Some(c)
                } else if sched.has_work() || in_flight.is_some() {
                    match rx.try_recv() {
                        Ok(c) => Some(c),
                        Err(std::sync::mpsc::TryRecvError::Empty) => None,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
                    }
                } else {
                    match rx.recv() {
                        Ok(c) => Some(c),
                        Err(_) => return,
                    }
                };
                for cmd in first.into_iter().chain(std::iter::from_fn(|| rx.try_recv().ok())) {
                    match cmd {
                        Cmd::Generate(req, tx) => {
                            if req.prompt.is_empty() || req.prompt.len() >= info.max_context {
                                let _ = tx.send(GenEvent::Error(format!(
                                    "prompt has {} tokens; the model context is {}",
                                    req.prompt.len(),
                                    info.max_context
                                )));
                                continue;
                            }
                            let id = next_id.fetch_add(1, Ordering::Relaxed);
                            let max_new = req.max_tokens.min(info.max_context - req.prompt.len());
                            let prefix_limit = req.embed_overrides.iter().map(|&(pos, _)| pos).min();
                            sched.add(NewSeq {
                                id,
                                tenant: req.tenant.clone(),
                                prompt: req.prompt.clone(),
                                max_new_tokens: max_new,
                                prefix_cache_limit: prefix_limit,
                                prefix_key: crate::kv::prefix_key(req.params.loops),
                            });
                            let seed = req
                                .params
                                .seed
                                .unwrap_or_else(|| id ^ 0x5eed_u64.wrapping_mul(std::process::id() as u64));
                            let grammar = req.grammar.clone();
                            let sample_params = Arc::new(req.params.clone());
                            seqs.insert(
                                id,
                                SeqCtx {
                                    tokens: req.prompt.clone(),
                                    prompt_len: req.prompt.len(),
                                    rng: Rng::new(seed),
                                    req,
                                    tx,
                                    cached: 0,
                                    grammar,
                                    spec_k: max_spec_cfg,
                                    pending: 0,
                                    rng_in_worker: false,
                                    finish_pending: false,
                                    sample_params,
                                    loops_sent: false,
                                },
                            );
                        }
                        Cmd::Embed(inputs, reply) => {
                            let _ = reply.send(backend.embed(&inputs));
                        }
                        Cmd::EncodeImage(w, h, rgb, reply) => {
                            let _ = reply.send(backend.encode_image(w, h, &rgb));
                        }
                        Cmd::Classify(inputs, reply) => {
                            let _ = reply.send(backend.classify(&inputs));
                        }
                        Cmd::Transcribe(samples, translate, lang, reply) => {
                            let _ = reply.send(backend.transcribe_audio(&samples, translate, lang.as_deref()));
                        }
                        Cmd::SynthesizeSpeech(text, voice, speed, reply) => {
                            let _ = reply.send(backend.synthesize_speech(&text, &voice, speed));
                        }
                        Cmd::GenerateMusic(prompt, dur, bpm, reply) => {
                            let _ = reply.send(backend.generate_music(&prompt, dur, bpm));
                        }
                        Cmd::GenerateVideo(prompt, w, h, fps, frames, reply) => {
                            let _ = reply.send(backend.generate_video(&prompt, w, h, fps, frames));
                        }
                    }
                }
                // Drop sequences whose client went away.
                let gone: Vec<SeqId> = seqs.iter().filter(|(_, c)| c.tx.is_closed()).map(|(&id, _)| id).collect();
                for id in gone {
                    sched.finish(id);
                    backend.release(id);
                    seqs.remove(&id);
                }
                // Async (overlap) scheduling: pipeline plain steps through the GPU worker. Steps that
                // need host state between tokens (grammar masks, speculative rounds) drain the
                // pipeline and run synchronously below.
                let n_live = sched.running() + sched.waiting();
                let spec_could_run = max_spec_cfg > 0
                    && (n_live <= 1 || (backend_batched_verify && spec_max_batch > 0 && n_live <= spec_max_batch));
                let pipeline = overlap.is_some() && !spec_could_run && seqs.values().all(|c| c.grammar.is_none());
                if let (Some(ov), false) = (&overlap, pipeline) {
                    if let Some(inf) = in_flight.take() {
                        complete_step(inf, ov, &mut seqs, &mut sched, backend.as_mut(), &st);
                    }
                    if seqs.values().any(|c| c.rng_in_worker) {
                        for (id, rng) in ov.take_rngs() {
                            if let Some(c) = seqs.get_mut(&id) {
                                c.rng = rng;
                            }
                        }
                        seqs.values_mut().for_each(|c| c.rng_in_worker = false);
                    }
                }
                if let (Some(ov), true) = (&overlap, pipeline) {
                    let t_sched = std::time::Instant::now();
                    let step = sched.schedule();
                    for &ev in &step.preempted {
                        backend.release(ev);
                        // The worker dropped its RNG with the release; the engine copy takes over.
                        if let Some(c) = seqs.get_mut(&ev) {
                            c.rng_in_worker = false;
                            c.loops_sent = false;
                        }
                    }
                    st.preemptions.fetch_add(step.preempted.len() as u64, Ordering::Relaxed);
                    if step.is_empty() {
                        if let Some(inf) = in_flight.take() {
                            complete_step(inf, ov, &mut seqs, &mut sched, backend.as_mut(), &st);
                        } else if sched.waiting() > 0 && sched.running() == 0 {
                            for (id, c) in seqs.drain() {
                                let _ = c.tx.send(GenEvent::Error("request does not fit in the KV cache".into()));
                                sched.finish(id);
                            }
                        }
                        continue;
                    }
                    let mut job = StepJob { mixed: backend_mixed, ..Default::default() };
                    let sample_spec = |c: &mut SeqCtx, greedy: bool| -> Option<SampleSpec> {
                        if greedy {
                            return None;
                        }
                        let rng_init = (!c.rng_in_worker).then(|| c.rng.clone());
                        c.rng_in_worker = true;
                        let hist = uses_penalties(&c.req.params).then(|| c.tokens[c.prompt_len..].to_vec());
                        Some(SampleSpec { params: c.sample_params.clone(), hist, rng_init })
                    };
                    for &id in &step.decode {
                        let c = seqs.get_mut(&id).unwrap();
                        let resolve_prev = c.pending > 0;
                        let tok = if resolve_prev { PLACEHOLDER } else { *c.tokens.last().unwrap() };
                        let greedy = fast_greedy(c);
                        job.decode.push(StepItem {
                            item: ForwardItem {
                                seq: id,
                                tokens: vec![tok],
                                start_pos: c.tokens.len() + c.pending - 1,
                                block_table: sched.kv.block_table(id).unwrap_or(&[]).to_vec(),
                                need_logits: true,
                                embed_overrides: vec![],
                            },
                            resolve_prev,
                            greedy,
                            sample: sample_spec(c, greedy),
                        });
                    }
                    for ch in &step.prefill {
                        let c = seqs.get_mut(&ch.seq).unwrap();
                        // The first chunk of an admission may start past 0 on a prefix-cache hit.
                        if ch.start == 0 || !c.loops_sent {
                            c.loops_sent = true;
                            if let Some(l) = c.req.params.loops {
                                backend.set_seq_loops(ch.seq, l);
                            }
                        }
                        if ch.start > 0 && c.cached == 0 && ch.start == ch.start / info.block_size * info.block_size {
                            c.cached = ch.start;
                        }
                        let chunk_end = (ch.start + ch.len).min(c.tokens.len());
                        let embed_overrides: Vec<(usize, Arc<Vec<f32>>)> = c
                            .req
                            .embed_overrides
                            .iter()
                            .filter(|&&(pos, _)| pos >= ch.start && pos < chunk_end)
                            .map(|(pos, emb)| (pos - ch.start, emb.clone()))
                            .collect();
                        let greedy = ch.last && fast_greedy(c);
                        job.prefill.push(StepItem {
                            item: ForwardItem {
                                seq: ch.seq,
                                tokens: c.tokens[ch.start..chunk_end].to_vec(),
                                start_pos: ch.start,
                                block_table: sched.kv.block_table(ch.seq).unwrap_or(&[]).to_vec(),
                                need_logits: ch.last,
                                embed_overrides,
                            },
                            resolve_prev: false,
                            greedy,
                            sample: if ch.last { sample_spec(c, greedy) } else { None },
                        });
                    }
                    let n_dec = job.decode.len();
                    let n_pre_tok: usize = job.prefill.iter().map(|i| i.item.tokens.len()).sum();
                    let sched_ms = t_sched.elapsed().as_secs_f64() * 1e3;
                    ov.submit(job);
                    // Optimistic bookkeeping for step N+1 (vLLM `_update_after_schedule`): prefill
                    // progress and one placeholder output per producing sequence.
                    let mut inf = InFlight {
                        producing: Vec::with_capacity(step.decode.len() + step.prefill.len()),
                        dec_ids: step.decode.clone(),
                        pre_ids: step.prefill.iter().map(|c| c.seq).collect(),
                    };
                    for ch in &step.prefill {
                        sched.prefill_done(ch);
                        st.prompt_tokens.fetch_add(ch.len as u64, Ordering::Relaxed);
                    }
                    let producing = step.decode.iter().copied().chain(step.prefill.iter().filter(|c| c.last).map(|c| c.seq));
                    for id in producing {
                        let c = seqs.get_mut(&id).unwrap();
                        let pos = c.tokens.len() + c.pending;
                        c.pending += 1;
                        c.finish_pending |= sched.commit(id, &[PLACEHOLDER]).unwrap_or(true);
                        inf.producing.push((id, pos));
                    }
                    st.async_steps.fetch_add(1, Ordering::Relaxed);
                    // Step N's outputs are processed while the worker runs step N+1.
                    let t_wait = std::time::Instant::now();
                    if let Some(prev) = in_flight.replace(inf) {
                        complete_step(prev, ov, &mut seqs, &mut sched, backend.as_mut(), &st);
                    }
                    if prof_every > 0 {
                        prof.add(n_dec, 0.0, n_pre_tok, 0.0, 0, t_wait.elapsed().as_secs_f64() * 1e3);
                        prof.sched_ms += sched_ms;
                        if prof.steps >= prof_every {
                            prof.report_and_reset();
                        }
                    }
                    st.overlap_steps.store(ov.stats.overlapped.load(Ordering::Relaxed), Ordering::Relaxed);
                    st.gpu_gap_us.store(ov.stats.gap_us.load(Ordering::Relaxed), Ordering::Relaxed);
                    st.running.store(sched.running() as u64, Ordering::Relaxed);
                    st.waiting.store(sched.waiting() as u64, Ordering::Relaxed);
                    st.kv_usage_permille.store((sched.kv.usage() * 1000.0) as u64, Ordering::Relaxed);
                    continue;
                }

                let t_sched = std::time::Instant::now();
                let step = sched.schedule();
                for &ev in &step.preempted {
                    backend.release(ev);
                    if let Some(c) = seqs.get_mut(&ev) {
                        c.loops_sent = false;
                    }
                }
                st.preemptions.fetch_add(step.preempted.len() as u64, Ordering::Relaxed);
                if step.is_empty() {
                    if sched.waiting() > 0 && sched.running() == 0 {
                        // Can't admit anything: the request is larger than the KV pool.
                        for (id, c) in seqs.drain() {
                            let _ = c.tx.send(GenEvent::Error("request does not fit in the KV cache".into()));
                            sched.finish(id);
                        }
                    }
                    continue;
                }
                let is_fast_greedy = |need_logits: bool, c: &SeqCtx| -> bool {
                    need_logits
                        && c.grammar.is_none()
                        && (c.req.params.temperature <= 1e-5 || c.req.params.top_k == 1)
                        && !c.req.params.logprobs
                        && c.req.params.top_logprobs == 0
                        && c.req.params.presence_penalty == 0.0
                        && c.req.params.frequency_penalty == 0.0
                        && c.req.params.repetition_penalty == 1.0
                        && c.req.params.logit_bias.is_empty()
                };
                // Device sampling request for a host-sampled row (no grammar / penalties / bias).
                let device_sampling = |need_logits: bool, greedy: bool, c: &mut SeqCtx| {
                    (backend_device_sampling && need_logits && !greedy && c.grammar.is_none())
                        .then(|| DeviceSampling::for_params(&c.req.params, &mut c.rng))
                        .flatten()
                };
                let mut decode_items: Vec<ForwardItem> = Vec::with_capacity(step.decode.len());
                let mut decode_greedy: Vec<bool> = Vec::with_capacity(step.decode.len());
                let mut decode_sampling: Vec<Option<DeviceSampling>> = Vec::with_capacity(step.decode.len());
                for &id in &step.decode {
                    let c = seqs.get_mut(&id).unwrap();
                    let it = ForwardItem {
                        seq: id,
                        tokens: vec![*c.tokens.last().unwrap()],
                        start_pos: c.tokens.len() - 1,
                        block_table: sched.kv.block_table(id).unwrap_or(&[]).to_vec(),
                        need_logits: true,
                        embed_overrides: vec![],
                    };
                    let g = is_fast_greedy(it.need_logits, c);
                    decode_greedy.push(g);
                    decode_sampling.push(device_sampling(it.need_logits, g, c));
                    decode_items.push(it);
                }
                let mut prefill_items = Vec::with_capacity(step.prefill.len());
                let mut prefill_greedy = Vec::with_capacity(step.prefill.len());
                let mut prefill_sampling: Vec<Option<DeviceSampling>> = Vec::with_capacity(step.prefill.len());
                for ch in &step.prefill {
                    let c = seqs.get_mut(&ch.seq).unwrap();
                    // The first chunk of an admission may start past 0 on a prefix-cache hit.
                    if ch.start == 0 || !c.loops_sent {
                        c.loops_sent = true;
                        if let Some(l) = c.req.params.loops {
                            backend.set_seq_loops(ch.seq, l);
                        }
                    }
                    if ch.start > 0 && c.cached == 0 && ch.start == ch.start / info.block_size * info.block_size {
                        c.cached = ch.start;
                    }
                    let chunk_end = ch.start + ch.len;
                    let embed_overrides: Vec<(usize, Arc<Vec<f32>>)> = c
                        .req
                        .embed_overrides
                        .iter()
                        .filter(|&&(pos, _)| pos >= ch.start && pos < chunk_end)
                        .map(|(pos, emb)| (pos - ch.start, emb.clone()))
                        .collect();
                    let it = ForwardItem {
                        seq: ch.seq,
                        tokens: c.tokens[ch.start..chunk_end].to_vec(),
                        start_pos: ch.start,
                        block_table: sched.kv.block_table(ch.seq).unwrap_or(&[]).to_vec(),
                        need_logits: ch.last,
                        embed_overrides,
                    };
                    let g = is_fast_greedy(it.need_logits, c);
                    prefill_greedy.push(g);
                    prefill_sampling.push(device_sampling(it.need_logits, g, c));
                    prefill_items.push(it);
                }
                let sched_ms = t_sched.elapsed().as_secs_f64() * 1e3;
                let mut ran_step = false;
                let t_dec = std::time::Instant::now();
                // vLLM V1 batched spec decode inside the step: decoders verify their drafts in place
                // of the plain decode pass; prefill chunks still run in this step.
                let spec_in_step = opts.spec_in_step
                    && backend_batched_verify
                    && decode_items.len() >= 2
                    && decode_items.len() <= spec_max_batch
                    && decode_items.iter().all(|it| seqs.get(&it.seq).is_none_or(|c| c.grammar.is_none()));
                if spec_in_step {
                    let ids: Vec<SeqId> = decode_items.iter().map(|it| it.seq).collect();
                    let r = spec_round(
                        &ids,
                        &mut seqs,
                        &mut sched,
                        backend.as_mut(),
                        &st,
                        &opts,
                        max_spec_cfg,
                        &mut suffix_drafter,
                    );
                    if matches!(r, SpecRound::Ran) {
                        ran_step = true;
                        decode_items.clear();
                        decode_greedy.clear();
                        decode_sampling.clear();
                    }
                }
                // One forward for decode rows + prefill chunks when the backend runs mixed batches.
                let fused = backend_mixed && !decode_items.is_empty() && !prefill_items.is_empty();
                let mut fused_prefill: Option<Vec<StepOutput>> = None;
                let decode_logits = if fused {
                    let mut all = decode_items.clone();
                    all.extend(prefill_items.iter().cloned());
                    let mut g = decode_greedy.clone();
                    g.extend_from_slice(&prefill_greedy);
                    let mut sp = decode_sampling.clone();
                    sp.extend_from_slice(&prefill_sampling);
                    match backend.forward_step_sampled(&all, &g, &sp) {
                        Ok(mut l) => {
                            ran_step = true;
                            for ch in &step.prefill {
                                sched.prefill_done(ch);
                                st.prompt_tokens.fetch_add(ch.len as u64, Ordering::Relaxed);
                            }
                            fused_prefill = Some(l.split_off(decode_items.len().min(l.len())));
                            l
                        }
                        Err(e) => {
                            let ids: Vec<SeqId> = all.iter().map(|it| it.seq).collect();
                            fail_seqs(&ids, &e, &mut seqs, &mut sched, backend.as_mut());
                            fused_prefill = Some(Vec::new());
                            Vec::new()
                        }
                    }
                } else if !decode_items.is_empty() {
                    match backend.forward_step_sampled(&decode_items, &decode_greedy, &decode_sampling) {
                        Ok(l) => {
                            ran_step = true;
                            l
                        }
                        Err(e) => {
                            let ids: Vec<SeqId> = decode_items.iter().map(|it| it.seq).collect();
                            fail_seqs(&ids, &e, &mut seqs, &mut sched, backend.as_mut());
                            Vec::new()
                        }
                    }
                } else {
                    Vec::new()
                };
                let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
                let t_pre = std::time::Instant::now();
                let prefill_logits = if let Some(pre) = fused_prefill {
                    pre
                } else if !prefill_items.is_empty() {
                    match backend.forward_step_sampled(&prefill_items, &prefill_greedy, &prefill_sampling) {
                        Ok(l) => {
                            ran_step = true;
                            for ch in &step.prefill {
                                sched.prefill_done(ch);
                                st.prompt_tokens.fetch_add(ch.len as u64, Ordering::Relaxed);
                            }
                            l
                        }
                        Err(e) => {
                            let ids: Vec<SeqId> = prefill_items.iter().map(|it| it.seq).collect();
                            fail_seqs(&ids, &e, &mut seqs, &mut sched, backend.as_mut());
                            Vec::new()
                        }
                    }
                } else {
                    Vec::new()
                };
                let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
                if !ran_step {
                    continue;
                }
                let t_emit = std::time::Instant::now();
                let mut spec_ms = 0.0f64;
                let n_dec = decode_items.len();
                let n_pre_tok: usize = prefill_items.iter().map(|i| i.tokens.len()).sum();
                let n_sampled = decode_greedy.iter().chain(prefill_greedy.iter()).filter(|&&g| !g).count();
                st.steps.fetch_add(1, Ordering::Relaxed);
                let emitted_pairs = decode_items
                    .iter()
                    .zip(&decode_sampling)
                    .filter(|(i, _)| i.need_logits)
                    .zip(decode_logits)
                    .chain(
                        prefill_items.iter().zip(&prefill_sampling).filter(|(i, _)| i.need_logits).zip(prefill_logits),
                    );
                for ((it, rs), step_out) in emitted_pairs {
                    let Some(c) = seqs.get_mut(&it.seq) else { continue };
                    let s = match step_out {
                        StepOutput::Logits(StepLogits::GreedyToken(tok)) => Sampled { token: tok, logprob: 0.0, top: vec![] },
                        StepOutput::Candidates(cand) => {
                            let got = rs.as_ref().and_then(|rs| sample_candidates(&cand, rs, &mut c.rng));
                            match got {
                                Some(s) => s,
                                None => {
                                    let e = anyhow::anyhow!("backend returned unusable sampling candidates");
                                    fail_seqs(&[it.seq], &e, &mut seqs, &mut sched, backend.as_mut());
                                    continue;
                                }
                            }
                        }
                        StepOutput::Logits(StepLogits::Full(mut row)) => {
                            if let (Some(g), Some(pieces), Some(smask)) =
                                (&c.grammar, &c.req.vocab_pieces, &c.req.special_mask)
                            {
                                g.mask_logits(pieces, smask, &c.req.stop_token_ids, &mut row);
                            }
                            let hist = &c.tokens[c.prompt_len..];
                            sample(&mut row, &c.req.params, hist, &mut c.rng)
                        }
                    };
                    if let (Some(g), Some(pieces)) = (&mut c.grammar, &c.req.vocab_pieces) {
                        if !c.req.stop_token_ids.contains(&s.token) {
                            if let Some(piece) = pieces.get(s.token as usize) {
                                g.advance(piece);
                            }
                        }
                    }
                    let _ = c.tx.send(GenEvent::Token { id: s.token, logprob: s.logprob, top: s.top });
                    c.tokens.push(s.token);
                    st.generated_tokens.fetch_add(1, Ordering::Relaxed);
                    let mut stop = c.req.stop_token_ids.contains(&s.token);
                    let mut at_max = sched.commit(it.seq, &[s.token]).unwrap_or(true);

                    // `vLLM`-style single-pass batched `m = K + 1` speculative loop (`DFlash` / `MTP` / `ngram`):
                    // Chains consecutive `propose_draft` + `verify_draft` steps directly without wasting an
                    // extra `m = 1` target pass between verification steps, while yielding immediately (`pending_cmd`)
                    // the microsecond any second request arrives!
                    let mut spec_rounds = 0usize;
                    let use_greedy_spec = is_fast_greedy(true, c);
                    let t_spec = std::time::Instant::now();
                    while !stop
                        && !at_max
                        && spec_rounds < 256
                        && (c.tokens.len() - c.prompt_len) < c.req.max_tokens
                        && max_spec_cfg > 0
                        && c.grammar.is_none()
                        && step.decode.len() <= 1
                        && step.prefill.is_empty()
                        && sched.waiting() == 0
                        && sched.running() == 1
                    {
                        if pending_cmd.is_none() {
                            pending_cmd = rx.try_recv().ok();
                        }
                        if pending_cmd.is_some() || c.tx.is_closed() {
                            break;
                        }
                        let rem_budget = (c.req.max_tokens - (c.tokens.len() - c.prompt_len)).min(c.spec_k.max(1));
                        let mut draft = if opts.model_spec_tokens > 0 {
                            let t_d = std::time::Instant::now();
                            let d = backend
                                .propose_draft(it.seq, &c.tokens, opts.model_spec_tokens.min(rem_budget))
                                .unwrap_or_default();
                            st.spec_draft_us.fetch_add(t_d.elapsed().as_micros() as u64, Ordering::Relaxed);
                            d
                        } else {
                            vec![]
                        };
                        let mut used_suffix = false;
                        if draft.is_empty() && opts.ngram_spec_tokens > 0 {
                            draft = suffix_drafter.draft(it.seq, &c.tokens, opts.ngram_spec_tokens.min(rem_budget));
                            used_suffix = !draft.is_empty();
                        }
                        if draft.is_empty() || !sched.kv.can_append(it.seq, draft.len()) {
                            break;
                        }
                        let base_len = c.tokens.len();
                        if sched.kv.append(it.seq, &draft).is_err() {
                            break;
                        }
                        let btable = sched.kv.block_table(it.seq).unwrap_or(&[]).to_vec();
                        let mut verify_in = Vec::with_capacity(1 + draft.len());
                        verify_in.push(*c.tokens.last().unwrap());
                        verify_in.extend_from_slice(&draft);

                        if use_greedy_spec {
                            let t_v = std::time::Instant::now();
                            match backend.verify_draft_greedy(it.seq, base_len - 1, &verify_in, &btable) {
                                Ok(v_toks) if v_toks.len() == verify_in.len() => {
                                    st.spec_verify_us.fetch_add(t_v.elapsed().as_micros() as u64, Ordering::Relaxed);
                                    st.steps.fetch_add(1, Ordering::Relaxed);
                                    let mut emitted_spec = Vec::with_capacity(draft.len() + 1);
                                    let mut all_matched = true;
                                    for (di, &cand) in draft.iter().enumerate() {
                                        let tok = v_toks[di];
                                        let _ = c.tx.send(GenEvent::Token { id: tok, logprob: 0.0, top: vec![] });
                                        c.tokens.push(tok);
                                        emitted_spec.push(tok);
                                        st.generated_tokens.fetch_add(1, Ordering::Relaxed);
                                        let hit_stop = c.req.stop_token_ids.contains(&tok);
                                        let hit_budget = (c.tokens.len() - c.prompt_len) >= c.req.max_tokens;
                                        if tok != cand || hit_stop || hit_budget {
                                            all_matched = false;
                                            break;
                                        }
                                    }
                                    if all_matched
                                        && (c.tokens.len() - c.prompt_len) < c.req.max_tokens
                                        && sched.kv.can_append(it.seq, 1)
                                    {
                                        let bonus_tok = v_toks[draft.len()];
                                        let _ = c.tx.send(GenEvent::Token { id: bonus_tok, logprob: 0.0, top: vec![] });
                                        c.tokens.push(bonus_tok);
                                        emitted_spec.push(bonus_tok);
                                        st.generated_tokens.fetch_add(1, Ordering::Relaxed);
                                    }
                                    at_max = sched.sync_after_spec(it.seq, base_len, &emitted_spec).unwrap_or(true);
                                    let accepted =
                                        if all_matched { draft.len() } else { emitted_spec.len().saturating_sub(1) };
                                    if used_suffix {
                                        suffix_drafter.observe(it.seq, draft.len(), accepted);
                                    }
                                    c.spec_k = if opts.fixed_spec_block {
                                        max_spec_cfg
                                    } else {
                                        next_spec_k(c.spec_k, draft.len(), accepted, max_spec_cfg)
                                    };
                                    st.spec_drafted.fetch_add(draft.len() as u64, Ordering::Relaxed);
                                    st.spec_accepted.fetch_add(accepted as u64, Ordering::Relaxed);
                                    st.spec_rounds.fetch_add(1, Ordering::Relaxed);
                                    backend.truncate_seq(it.seq, c.tokens.len() - 1);
                                    stop = c.tokens.last().is_some_and(|t| c.req.stop_token_ids.contains(t));
                                    spec_rounds += 1;
                                }
                                other => {
                                    st.spec_verify_us.fetch_add(t_v.elapsed().as_micros() as u64, Ordering::Relaxed);
                                    if let Err(e) = &other {
                                        exit_on_sticky_device_error("verify_draft", e);
                                    }
                                    let _ = sched.kv.truncate(it.seq, base_len);
                                    backend.truncate_seq(it.seq, base_len - 1);
                                    break;
                                }
                            }
                        } else {
                            let t_v = std::time::Instant::now();
                            match backend.verify_draft(it.seq, base_len - 1, &verify_in, &btable) {
                                Ok(mut v_rows) if v_rows.len() == verify_in.len() => {
                                    st.spec_verify_us.fetch_add(t_v.elapsed().as_micros() as u64, Ordering::Relaxed);
                                    st.steps.fetch_add(1, Ordering::Relaxed);
                                    let mut emitted_spec = Vec::with_capacity(draft.len() + 1);
                                    let mut all_matched = true;
                                    for (di, &cand) in draft.iter().enumerate() {
                                        let v_hist = &c.tokens[c.prompt_len..];
                                        let vs = sample(&mut v_rows[di], &c.req.params, v_hist, &mut c.rng);
                                        let _ = c.tx.send(GenEvent::Token {
                                            id: vs.token,
                                            logprob: vs.logprob,
                                            top: vs.top,
                                        });
                                        c.tokens.push(vs.token);
                                        emitted_spec.push(vs.token);
                                        st.generated_tokens.fetch_add(1, Ordering::Relaxed);
                                        let hit_stop = c.req.stop_token_ids.contains(&vs.token);
                                        let hit_budget = (c.tokens.len() - c.prompt_len) >= c.req.max_tokens;
                                        if vs.token != cand || hit_stop || hit_budget {
                                            all_matched = false;
                                            break;
                                        }
                                    }
                                    if all_matched
                                        && (c.tokens.len() - c.prompt_len) < c.req.max_tokens
                                        && sched.kv.can_append(it.seq, 1)
                                    {
                                        let v_hist = &c.tokens[c.prompt_len..];
                                        let bonus = sample(&mut v_rows[draft.len()], &c.req.params, v_hist, &mut c.rng);
                                        let _ = c.tx.send(GenEvent::Token {
                                            id: bonus.token,
                                            logprob: bonus.logprob,
                                            top: bonus.top,
                                        });
                                        c.tokens.push(bonus.token);
                                        emitted_spec.push(bonus.token);
                                        st.generated_tokens.fetch_add(1, Ordering::Relaxed);
                                    }
                                    at_max = sched.sync_after_spec(it.seq, base_len, &emitted_spec).unwrap_or(true);
                                    let accepted =
                                        if all_matched { draft.len() } else { emitted_spec.len().saturating_sub(1) };
                                    if used_suffix {
                                        suffix_drafter.observe(it.seq, draft.len(), accepted);
                                    }
                                    c.spec_k = if opts.fixed_spec_block {
                                        max_spec_cfg
                                    } else {
                                        next_spec_k(c.spec_k, draft.len(), accepted, max_spec_cfg)
                                    };
                                    st.spec_drafted.fetch_add(draft.len() as u64, Ordering::Relaxed);
                                    st.spec_accepted.fetch_add(accepted as u64, Ordering::Relaxed);
                                    st.spec_rounds.fetch_add(1, Ordering::Relaxed);
                                    backend.truncate_seq(it.seq, c.tokens.len() - 1);
                                    stop = c.tokens.last().is_some_and(|t| c.req.stop_token_ids.contains(t));
                                    spec_rounds += 1;
                                }
                                other => {
                                    st.spec_verify_us.fetch_add(t_v.elapsed().as_micros() as u64, Ordering::Relaxed);
                                    if let Err(e) = &other {
                                        exit_on_sticky_device_error("verify_draft", e);
                                    }
                                    let _ = sched.kv.truncate(it.seq, base_len);
                                    backend.truncate_seq(it.seq, base_len - 1);
                                    break;
                                }
                            }
                        }
                    }

                    if spec_rounds > 0 {
                        spec_ms += t_spec.elapsed().as_secs_f64() * 1e3;
                    }
                    let generated = c.tokens.len() - c.prompt_len;
                    let stop = c.tokens.last().is_some_and(|t| c.req.stop_token_ids.contains(t));
                    if stop || at_max || generated >= c.req.max_tokens {
                        let reason = if stop { FinishReason::Stop } else { FinishReason::Length };
                        let _ = c.tx.send(GenEvent::Done {
                            reason,
                            prompt_tokens: c.prompt_len,
                            completion_tokens: generated,
                            cached_tokens: c.cached,
                        });
                        st.cached_prompt_tokens.fetch_add(c.cached as u64, Ordering::Relaxed);
                        sched.finish(it.seq);
                        backend.release(it.seq);
                        seqs.remove(&it.seq);
                    }
                }
                // Batched speculative rounds (B >= 2): draft for every decoding sequence, then verify
                // all drafts in ONE forward pass (rows = sum of K_i + 1). A sequence without a draft
                // rides along as a plain decode row. Lossless at any temperature (sample-and-compare
                // against a deterministic draft). Yields to new requests between rounds.
                let all_decoding = n_dec >= 2
                    && !opts.spec_in_step
                    && backend_batched_verify
                    && n_dec <= spec_max_batch
                    && max_spec_cfg > 0
                    && step.prefill.is_empty()
                    && sched.waiting() == 0
                    && sched.running() == n_dec
                    && decode_items.iter().all(|it| seqs.get(&it.seq).is_none_or(|c| c.grammar.is_none()));
                let mut spec_rounds = 0usize;
                let t_spec = std::time::Instant::now();
                while all_decoding && spec_rounds < 256 {
                    if pending_cmd.is_none() {
                        pending_cmd = rx.try_recv().ok();
                    }
                    if pending_cmd.is_some() {
                        break;
                    }
                    let ids: Vec<SeqId> =
                        decode_items.iter().map(|it| it.seq).filter(|id| seqs.contains_key(id)).collect();
                    if ids.len() < 2 {
                        break;
                    }
                    match spec_round(
                        &ids,
                        &mut seqs,
                        &mut sched,
                        backend.as_mut(),
                        &st,
                        &opts,
                        max_spec_cfg,
                        &mut suffix_drafter,
                    ) {
                        SpecRound::Ran => spec_rounds += 1,
                        SpecRound::NoDrafts | SpecRound::Failed => break,
                    }
                }
                if all_decoding {
                    spec_ms += t_spec.elapsed().as_secs_f64() * 1e3;
                }
                if prof_every > 0 {
                    prof.add(n_dec, dec_ms, n_pre_tok, pre_ms, n_sampled, t_emit.elapsed().as_secs_f64() * 1e3);
                    prof.spec_ms += spec_ms;
                    prof.sched_ms += sched_ms;
                    if prof.steps >= prof_every {
                        prof.report_and_reset();
                    }
                }
                st.running.store(sched.running() as u64, Ordering::Relaxed);
                st.waiting.store(sched.waiting() as u64, Ordering::Relaxed);
                st.kv_usage_permille.store((sched.kv.usage() * 1000.0) as u64, Ordering::Relaxed);
            }
        })
        .expect("spawn engine thread");
    EngineHandle { tx, stats, info }
}

/// Deterministic stand-in backend for API tests and `--backend mock` dry runs. It
/// "generates" token (last + 1) % vocab, so output is predictable. Never used for real
/// inference; `tuerillm serve` refuses it unless explicitly requested.
pub struct MockBackend {
    pub info: BackendInfo,
}

impl MockBackend {
    pub fn new(vocab: usize) -> Self {
        Self { info: BackendInfo { num_kv_blocks: 4096, block_size: 16, vocab, max_context: 32768 } }
    }
}

impl Backend for MockBackend {
    fn info(&self) -> BackendInfo {
        self.info
    }
    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        Ok(items
            .iter()
            .filter(|i| i.need_logits)
            .map(|i| {
                let mut row = vec![0.0f32; self.info.vocab];
                let next = (*i.tokens.last().unwrap() as usize + 1) % self.info.vocab;
                row[next] = 20.0;
                row
            })
            .collect())
    }
    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        Ok(inputs
            .iter()
            .map(|toks| {
                let mut v = vec![0f32; 1024];
                for (i, t) in toks.iter().enumerate() {
                    v[(*t as usize * 31 + i) % 1024] += 1.0;
                }
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                v.iter_mut().for_each(|x| *x /= n);
                v
            })
            .collect())
    }
    fn classify(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<(String, f32)>>> {
        Ok(inputs
            .iter()
            .map(|toks| {
                let raw: f32 = toks.iter().map(|&t| (t as f32 * 0.017).sin()).sum::<f32>();
                let p_pos = 1.0 / (1.0 + (-raw).exp());
                vec![("LABEL_1".into(), p_pos), ("LABEL_0".into(), 1.0 - p_pos)]
            })
            .collect())
    }
    fn transcribe_audio(
        &mut self,
        samples_16k: &[f32],
        translate_to_en: bool,
        language: Option<&str>,
    ) -> Result<String> {
        let (frames, _mel) = crate::media::log_mel_spectrogram(samples_16k, 80);
        let secs = samples_16k.len() as f32 / 16_000.0;
        let mode = if translate_to_en { "translated" } else { "transcribed" };
        let lang = language.unwrap_or("en");
        Ok(format!("[{mode} {lang} {:.2}s ({frames} mel frames)]", secs))
    }
    fn synthesize_speech(&mut self, text: &str, voice: &str, speed: f32) -> Result<(u32, Vec<f32>)> {
        Ok((24_000, crate::media::synthesize_speech_24k(text, voice, speed, &[0.15, -0.1, 0.25])))
    }
    fn generate_music(&mut self, prompt: &str, duration_secs: f32, bpm: f32) -> Result<(u32, Vec<f32>)> {
        Ok((32_000, crate::media::synthesize_music_stereo_32k(prompt, duration_secs, bpm, &[0.1, -0.05])))
    }
    fn generate_video(&mut self, prompt: &str, width: u32, height: u32, fps: u32, num_frames: u32) -> Result<Vec<u8>> {
        let w = width.clamp(16, 1280) as usize;
        let h = height.clamp(16, 720) as usize;
        let nf = num_frames.clamp(1, 120) as usize;
        let seed = prompt.bytes().fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
        let mut frames = Vec::with_capacity(nf);
        for f in 0..nf {
            let mut rgb = vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let p = (y * w + x) * 3;
                    rgb[p] = ((x * 255 / w.max(1) + f * 7 + (seed as usize & 63)) & 0xff) as u8;
                    rgb[p + 1] = ((y * 255 / h.max(1) + f * 5) & 0xff) as u8;
                    rgb[p + 2] = (((x + y) * 128 / (w + h).max(1) + (seed as usize >> 4)) & 0xff) as u8;
                }
            }
            frames.push(rgb);
        }
        crate::media::encode_avi_rgb24(w as u32, h as u32, fps.clamp(1, 60), &frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn many_concurrent_requests() {
        let h = spawn(
            Box::new(MockBackend::new(1000)),
            EngineOptions { max_batch_tokens: 64, max_seqs: 8, prefix_cache: true, ..Default::default() },
            "t",
        );
        let mut rxs = vec![];
        for i in 0..20u32 {
            rxs.push(h.generate(GenRequest {
                tenant: if i % 2 == 0 { "a".into() } else { "b".into() },
                prompt: (0..40).map(|x| x + i).collect(),
                params: SamplingParams { temperature: 0.0, ..Default::default() },
                max_tokens: 5,
                stop_token_ids: vec![],
                grammar: None,
                vocab_pieces: None,
                special_mask: None,
                embed_overrides: vec![],
            }));
        }
        for (i, mut rx) in rxs.into_iter().enumerate() {
            let mut toks = vec![];
            loop {
                match rx.recv().await.unwrap() {
                    GenEvent::Token { id, .. } => toks.push(id),
                    GenEvent::Done { reason, completion_tokens, .. } => {
                        assert_eq!(reason, FinishReason::Length);
                        assert_eq!(completion_tokens, 5);
                        break;
                    }
                    GenEvent::Error(e) => panic!("{e}"),
                }
            }
            let start = 39 + i as u32 + 1;
            assert_eq!(toks, (start..start + 5).collect::<Vec<_>>());
        }
        // Shared 32-token prefixes (2 full blocks) should have hit the cache.
        assert!(h.embed(vec![vec![1, 2, 3]]).await.unwrap()[0].len() == 1024);
    }

    #[tokio::test]
    async fn stop_token_and_cancel() {
        let h = spawn(
            Box::new(MockBackend::new(100)),
            EngineOptions { max_batch_tokens: 64, max_seqs: 8, prefix_cache: false, ..Default::default() },
            "t2",
        );
        let mut rx = h.generate(GenRequest {
            tenant: "a".into(),
            prompt: vec![10],
            params: SamplingParams { temperature: 0.0, ..Default::default() },
            max_tokens: 50,
            stop_token_ids: vec![13],
            grammar: None,
            vocab_pieces: None,
            special_mask: None,
            embed_overrides: vec![],
        });
        let mut n = 0;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenEvent::Token { .. } => n += 1,
                GenEvent::Done { reason, .. } => {
                    assert_eq!(reason, FinishReason::Stop);
                    break;
                }
                GenEvent::Error(e) => panic!("{e}"),
            }
        }
        assert_eq!(n, 3);
        let rx = h.generate(GenRequest {
            tenant: "a".into(),
            prompt: vec![1],
            params: Default::default(),
            max_tokens: 10_000,
            stop_token_ids: vec![],
            grammar: None,
            vocab_pieces: None,
            special_mask: None,
            embed_overrides: vec![],
        });
        drop(rx); // client disconnect must not wedge the engine
        let mut rx = h.generate(GenRequest {
            tenant: "a".into(),
            prompt: vec![1],
            params: SamplingParams { temperature: 0.0, ..Default::default() },
            max_tokens: 2,
            stop_token_ids: vec![],
            grammar: None,
            vocab_pieces: None,
            special_mask: None,
            embed_overrides: vec![],
        });
        assert!(matches!(rx.recv().await, Some(GenEvent::Token { id: 2, .. })));
    }

    #[tokio::test]
    async fn batched_speculative_verification_accept_and_rollback() {
        struct DraftMockBackend {
            inner: MockBackend,
            corrupt_every_second: bool,
        }
        impl Backend for DraftMockBackend {
            fn info(&self) -> BackendInfo {
                self.inner.info()
            }
            fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
                self.inner.forward(items)
            }
            fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
                self.inner.embed(inputs)
            }
            fn propose_draft(&mut self, _seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
                let mut cur = *tokens.last().unwrap();
                let mut out = Vec::with_capacity(max_draft);
                for i in 0..max_draft {
                    cur = (cur + 1) % (self.inner.info.vocab as u32);
                    if self.corrupt_every_second && i == 1 {
                        out.push(999); // deliberate mismatch at draft index 1 -> tests partial accept + rollback!
                    } else {
                        out.push(cur);
                    }
                }
                Ok(out)
            }
        }

        for corrupt in [false, true] {
            let h = spawn(
                Box::new(DraftMockBackend { inner: MockBackend::new(1000), corrupt_every_second: corrupt }),
                EngineOptions {
                    max_batch_tokens: 64,
                    max_seqs: 4,
                    prefix_cache: true,
                    ngram_spec_tokens: 0,
                    model_spec_tokens: 3,
                    ..Default::default()
                },
                "spec-test",
            );
            let mut rx = h.generate(GenRequest {
                tenant: "a".into(),
                prompt: vec![10, 11, 12, 13],
                params: SamplingParams { temperature: 0.0, ..Default::default() },
                max_tokens: 12,
                stop_token_ids: vec![],
                grammar: None,
                vocab_pieces: None,
                special_mask: None,
                embed_overrides: vec![],
            });
            let mut toks = Vec::new();
            while let Some(ev) = rx.recv().await {
                match ev {
                    GenEvent::Token { id, .. } => toks.push(id),
                    GenEvent::Done { reason, completion_tokens, .. } => {
                        assert_eq!(reason, FinishReason::Length);
                        assert_eq!(completion_tokens, 12);
                        break;
                    }
                    GenEvent::Error(e) => panic!("{e}"),
                }
            }
            // Lossless guarantee: output MUST equal [14, 15, ..., 25] regardless of draft hit or mismatch!
            assert_eq!(toks, (14..26).collect::<Vec<u32>>(), "corrupt={corrupt}");
        }
    }

    #[tokio::test]
    async fn splits_decode_and_prefill_batches_and_uses_fast_greedy() {
        use std::sync::Mutex;
        type BatchTrace = Vec<(Vec<usize>, Vec<bool>)>;
        let recorded: Arc<Mutex<BatchTrace>> = Arc::new(Mutex::new(Vec::new()));
        let rec = recorded.clone();
        struct SplitSpyBackend {
            inner: MockBackend,
            rec: Arc<Mutex<BatchTrace>>,
        }
        impl Backend for SplitSpyBackend {
            fn info(&self) -> BackendInfo {
                self.inner.info()
            }
            fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
                self.inner.forward(items)
            }
            fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
                assert_eq!(items.len(), fast_greedy.len());
                // Decode items always have tokens.len() == 1 and start_pos > 0; never mix decode and multi-token prefill!
                let lens: Vec<usize> = items.iter().map(|i| i.tokens.len()).collect();
                let has_decode = items.iter().any(|i| i.tokens.len() == 1 && i.start_pos > 0 && i.need_logits);
                let has_multi_prefill = items.iter().any(|i| i.tokens.len() > 1);
                assert!(!(has_decode && has_multi_prefill), "mixed decode & prefill in one call: {lens:?}");
                self.rec.lock().unwrap().push((lens, fast_greedy.to_vec()));
                Ok(items
                    .iter()
                    .zip(fast_greedy.iter())
                    .filter(|(it, _)| it.need_logits)
                    .map(|(it, &fg)| {
                        let next = (*it.tokens.last().unwrap() as usize + 1) % self.inner.info.vocab;
                        if fg {
                            StepLogits::GreedyToken(next as u32)
                        } else {
                            let mut row = vec![0.0f32; self.inner.info.vocab];
                            row[next] = 20.0;
                            StepLogits::Full(row)
                        }
                    })
                    .collect())
            }
            fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
                self.inner.embed(inputs)
            }
        }

        let h = spawn(
            Box::new(SplitSpyBackend { inner: MockBackend::new(256), rec }),
            EngineOptions { max_batch_tokens: 16, max_seqs: 8, prefix_cache: false, ..Default::default() },
            "split-spy",
        );
        let mut rx1 = h.generate(GenRequest {
            tenant: "a".into(),
            prompt: vec![1, 2, 3, 4],
            params: SamplingParams { temperature: 0.0, ..Default::default() },
            max_tokens: 4,
            stop_token_ids: vec![],
            grammar: None,
            vocab_pieces: None,
            special_mask: None,
            embed_overrides: vec![],
        });
        // Wait for rx1 to enter decode, then submit a multi-chunk prefill request concurrently!
        let first_tok = rx1.recv().await.unwrap();
        assert!(matches!(first_tok, GenEvent::Token { id: 5, logprob: lp, .. } if lp == 0.0));
        let mut rx2 = h.generate(GenRequest {
            tenant: "b".into(),
            prompt: (10..40).collect(),
            params: SamplingParams { temperature: 0.0, logprobs: true, ..Default::default() },
            max_tokens: 2,
            stop_token_ids: vec![],
            grammar: None,
            vocab_pieces: None,
            special_mask: None,
            embed_overrides: vec![],
        });
        while !matches!(rx1.recv().await.unwrap(), GenEvent::Done { .. }) {}
        let mut saw_neg_lp = false;
        while let Some(ev) = rx2.recv().await {
            match ev {
                GenEvent::Token { logprob, .. } => saw_neg_lp |= logprob < 0.0,
                GenEvent::Done { .. } => break,
                GenEvent::Error(e) => panic!("{e}"),
            }
        }
        assert!(saw_neg_lp, "logprobs=true must take Full path and compute negative logprob");
        let calls = recorded.lock().unwrap();
        assert!(calls.iter().any(|(_, fg)| fg.iter().any(|&b| b)), "greedy request must set fast_greedy=true");
    }

    #[tokio::test]
    async fn multimodal_embed_overrides_never_collide_in_prefix_cache() {
        let h = spawn(
            Box::new(MockBackend::new(256)),
            EngineOptions { max_batch_tokens: 64, max_seqs: 4, prefix_cache: true, ..Default::default() },
            "mm-cache",
        );
        // 32-token shared system prompt (2 blocks of 16) + 16 [IMG] tokens at 32..48 + 4 query tokens at 48..52.
        let prompt: Vec<u32> = (0..52).collect();
        let overrides: Vec<(usize, Arc<Vec<f32>>)> = (32..48).map(|p| (p, Arc::new(vec![1.0f32; 8]))).collect();
        for expected_cached in [0usize, 32usize] {
            let mut rx = h.generate(GenRequest {
                tenant: "a".into(),
                prompt: prompt.clone(),
                params: SamplingParams { temperature: 0.0, ..Default::default() },
                max_tokens: 1,
                stop_token_ids: vec![],
                grammar: None,
                vocab_pieces: None,
                special_mask: None,
                embed_overrides: overrides.clone(),
            });
            while let Some(ev) = rx.recv().await {
                if let GenEvent::Done { cached_tokens, .. } = ev {
                    assert_eq!(cached_tokens, expected_cached, "only blocks strictly before pos=32 may cache");
                    break;
                }
            }
        }
    }

    #[tokio::test]
    async fn batched_speculative_rounds_are_lossless_for_concurrent_requests() {
        use std::sync::atomic::AtomicUsize;
        struct BatchDraftMock {
            inner: MockBackend,
            corrupt: bool,
            batched_calls: Arc<AtomicUsize>,
        }
        impl Backend for BatchDraftMock {
            fn info(&self) -> BackendInfo {
                self.inner.info()
            }
            fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
                self.inner.forward(items)
            }
            fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
                self.inner.embed(inputs)
            }
            fn propose_draft(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
                // Odd sequences get no draft (plain decode row inside the batched pass).
                if seq % 2 == 1 && self.corrupt {
                    return Ok(vec![]);
                }
                let mut cur = *tokens.last().unwrap();
                Ok((0..max_draft)
                    .map(|i| {
                        cur = (cur + 1) % 1000;
                        if self.corrupt && i == 1 {
                            999
                        } else {
                            cur
                        }
                    })
                    .collect())
            }
            fn batched_verify(&self) -> bool {
                true
            }
            fn verify_batch(&mut self, items: &[ForwardItem], greedy: bool) -> Result<Vec<Vec<StepLogits>>> {
                self.batched_calls.fetch_add(1, Ordering::Relaxed);
                verify_each(self, items, greedy)
            }
        }
        for (corrupt, temperature) in [(false, 0.0), (true, 0.0), (true, 0.8)] {
            let calls = Arc::new(AtomicUsize::new(0));
            let h = spawn(
                Box::new(BatchDraftMock { inner: MockBackend::new(1000), corrupt, batched_calls: calls.clone() }),
                EngineOptions {
                    max_batch_tokens: 64,
                    max_seqs: 4,
                    prefix_cache: false,
                    ngram_spec_tokens: 0,
                    model_spec_tokens: 4,
                    ..Default::default()
                },
                "batch-spec-test",
            );
            let starts = [10u32, 100, 300];
            let mut rxs: Vec<_> = starts
                .iter()
                .map(|&s0| {
                    h.generate(GenRequest {
                        tenant: "a".into(),
                        prompt: vec![s0, s0 + 1, s0 + 2],
                        params: SamplingParams { temperature, ..Default::default() },
                        max_tokens: 20,
                        stop_token_ids: vec![],
                        grammar: None,
                        vocab_pieces: None,
                        special_mask: None,
                        embed_overrides: vec![],
                    })
                })
                .collect();
            for (rx, &s0) in rxs.iter_mut().zip(&starts) {
                let mut toks = Vec::new();
                while let Some(ev) = rx.recv().await {
                    match ev {
                        GenEvent::Token { id, .. } => toks.push(id),
                        GenEvent::Done { completion_tokens, .. } => {
                            assert_eq!(completion_tokens, 20);
                            break;
                        }
                        GenEvent::Error(e) => panic!("{e}"),
                    }
                }
                // The mock's logits are a sharp one-hot (+20), so temperature 0.8 still picks it.
                assert_eq!(toks, (s0 + 3..s0 + 23).collect::<Vec<u32>>(), "corrupt={corrupt} t={temperature}");
            }
            assert!(calls.load(Ordering::Relaxed) > 0, "batched speculative rounds never ran");
        }
    }

    #[tokio::test]
    async fn spec_round_uses_single_propose_draft_batch_call() {
        use std::sync::atomic::AtomicUsize;

        struct BatchDraftCounter {
            inner: MockBackend,
            single_calls: Arc<AtomicUsize>,
            batch_calls: Arc<AtomicUsize>,
            max_batch_seen: Arc<AtomicUsize>,
        }
        impl Backend for BatchDraftCounter {
            fn info(&self) -> BackendInfo {
                self.inner.info()
            }
            fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
                self.inner.forward(items)
            }
            fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
                self.inner.embed(inputs)
            }
            fn propose_draft(&mut self, _seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
                self.single_calls.fetch_add(1, Ordering::Relaxed);
                let mut cur = *tokens.last().unwrap();
                Ok((0..max_draft)
                    .map(|_| {
                        cur = (cur + 1) % 1000;
                        cur
                    })
                    .collect())
            }
            fn propose_draft_batch(&mut self, reqs: &[(SeqId, &[u32], usize)]) -> Result<Vec<Vec<u32>>> {
                self.batch_calls.fetch_add(1, Ordering::Relaxed);
                self.max_batch_seen.fetch_max(reqs.len(), Ordering::Relaxed);
                Ok(reqs
                    .iter()
                    .map(|&(_, toks, max_d)| {
                        let mut cur = *toks.last().unwrap();
                        (0..max_d)
                            .map(|_| {
                                cur = (cur + 1) % 1000;
                                cur
                            })
                            .collect()
                    })
                    .collect())
            }
            fn batched_verify(&self) -> bool {
                true
            }
            fn verify_batch(&mut self, items: &[ForwardItem], greedy: bool) -> Result<Vec<Vec<StepLogits>>> {
                verify_each(self, items, greedy)
            }
        }

        for async_scheduling in [false, true] {
            let single = Arc::new(AtomicUsize::new(0));
            let batch = Arc::new(AtomicUsize::new(0));
            let max_b = Arc::new(AtomicUsize::new(0));
            let h = spawn(
                Box::new(BatchDraftCounter {
                    inner: MockBackend::new(1000),
                    single_calls: single.clone(),
                    batch_calls: batch.clone(),
                    max_batch_seen: max_b.clone(),
                }),
                EngineOptions {
                    max_batch_tokens: 128,
                    max_seqs: 8,
                    prefix_cache: false,
                    ngram_spec_tokens: 0,
                    model_spec_tokens: 3,
                    async_scheduling,
                    ..Default::default()
                },
                "batch-draft-test",
            );
            let starts = [10u32, 100, 200, 300, 400];
            let mut rxs: Vec<_> = starts
                .iter()
                .map(|&s0| {
                    h.generate(GenRequest {
                        tenant: "a".into(),
                        prompt: vec![s0, s0 + 1, s0 + 2],
                        params: SamplingParams { temperature: 0.0, ..Default::default() },
                        max_tokens: 18,
                        stop_token_ids: vec![],
                        grammar: None,
                        vocab_pieces: None,
                        special_mask: None,
                        embed_overrides: vec![],
                    })
                })
                .collect();
            for (rx, &s0) in rxs.iter_mut().zip(&starts) {
                let mut toks = Vec::new();
                while let Some(ev) = rx.recv().await {
                    match ev {
                        GenEvent::Token { id, .. } => toks.push(id),
                        GenEvent::Done { completion_tokens, .. } => {
                            assert_eq!(completion_tokens, 18);
                            break;
                        }
                        GenEvent::Error(e) => panic!("{e}"),
                    }
                }
                assert_eq!(toks, (s0 + 3..s0 + 21).collect::<Vec<u32>>());
            }
            assert!(batch.load(Ordering::Relaxed) > 0, "async={async_scheduling}: propose_draft_batch never called");
            assert!(
                max_b.load(Ordering::Relaxed) >= 2,
                "async={async_scheduling}: expected multi-seq propose_draft_batch call, got max B={}",
                max_b.load(Ordering::Relaxed)
            );
        }
    }

    /// Records the loop count each sequence was given and the K in force on every forward.
    type LoopLogEntry = (SeqId, Option<u32>, usize);
    struct LoopSpy {
        inner: MockBackend,
        loops: HashMap<SeqId, u32>,
        log: Arc<std::sync::Mutex<Vec<LoopLogEntry>>>,
    }
    impl Backend for LoopSpy {
        fn info(&self) -> BackendInfo {
            self.inner.info()
        }
        fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
            let mut log = self.log.lock().unwrap();
            for i in items {
                log.push((i.seq, self.loops.get(&i.seq).copied(), i.start_pos));
            }
            drop(log);
            self.inner.forward(items)
        }
        fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
            self.inner.embed(inputs)
        }
        fn set_seq_loops(&mut self, seq: SeqId, loops: u32) {
            self.loops.insert(seq, loops);
        }
        fn release(&mut self, seq: SeqId) {
            self.loops.remove(&seq);
        }
    }

    fn loop_req(prompt: Vec<u32>, loops: Option<u32>) -> GenRequest {
        GenRequest {
            tenant: "a".into(),
            prompt,
            params: SamplingParams { temperature: 0.0, loops, ..Default::default() },
            max_tokens: 6,
            stop_token_ids: vec![],
            grammar: None,
            vocab_pieces: None,
            special_mask: None,
            embed_overrides: vec![],
        }
    }

    async fn drain(mut rx: mpsc::UnboundedReceiver<GenEvent>) {
        while let Some(ev) = rx.recv().await {
            match ev {
                GenEvent::Done { .. } => break,
                GenEvent::Error(e) => panic!("{e}"),
                _ => {}
            }
        }
    }

    #[tokio::test]
    async fn per_sequence_loop_count_reaches_backend_and_prefix_cache_is_per_k() {
        for async_scheduling in [false, true] {
            let log = Arc::new(std::sync::Mutex::new(Vec::new()));
            let h = spawn(
                Box::new(LoopSpy { inner: MockBackend::new(1000), loops: HashMap::new(), log: log.clone() }),
                EngineOptions {
                    max_batch_tokens: 128,
                    max_seqs: 8,
                    prefix_cache: true,
                    async_scheduling,
                    ..Default::default()
                },
                "loop-spy",
            );
            let p: Vec<u32> = (0..40).collect();
            // Sequential: K=4 (cold), K=4 (prefix hit), K=1 (same tokens: must NOT hit), K=1 (hit).
            let order = [4u32, 4, 1, 1];
            for &k in &order {
                drain(h.generate(loop_req(p.clone(), Some(k)))).await;
            }
            // Concurrent mixed K on different prompts: decode batches mix K.
            let rxs: Vec<_> = [1u32, 2, 3, 4]
                .iter()
                .map(|&k| h.generate(loop_req((0..20).map(|x| x + 100 * k).collect(), Some(k))))
                .collect();
            for rx in rxs {
                drain(rx).await;
            }
            let log = log.lock().unwrap().clone();
            let mut ids: Vec<SeqId> = log.iter().map(|e| e.0).collect();
            ids.sort();
            ids.dedup();
            assert_eq!(ids.len(), 8, "async={async_scheduling}");
            let expect = [4u32, 4, 1, 1, 1, 2, 3, 4];
            for (id, k) in ids.iter().zip(expect) {
                for e in log.iter().filter(|e| e.0 == *id) {
                    assert_eq!(e.1, Some(k), "async={async_scheduling} seq {id} forwarded with wrong K");
                }
            }
            let first_start = |id: SeqId| log.iter().find(|e| e.0 == id).unwrap().2;
            assert_eq!(first_start(ids[0]), 0);
            assert!(first_start(ids[1]) > 0, "async={async_scheduling}: same-K prefix should hit");
            assert_eq!(first_start(ids[2]), 0, "async={async_scheduling}: K=1 must not reuse K=4 prefix");
            assert!(first_start(ids[3]) > 0, "async={async_scheduling}: K=1 prefix should hit after K=1 run");
        }
    }

    #[test]
    fn adaptive_spec_k_grows_on_full_accept_and_shrinks_on_reject() {
        assert_eq!(super::next_spec_k(3, 3, 3, 15), 6);
        assert_eq!(super::next_spec_k(12, 12, 12, 15), 15);
        assert_eq!(super::next_spec_k(8, 8, 2, 15), 3);
        assert_eq!(super::next_spec_k(4, 4, 0, 15), 1);
        assert_eq!(super::next_spec_k(1, 1, 1, 1), 1);
    }

    /// Deterministic but non-trivial logits: a function of (input token, position) only, so a
    /// request's output depends on its own history and RNG, never on batch composition.
    fn noisy_row(tok: u32, pos: usize, v: usize) -> Vec<f32> {
        (0..v)
            .map(|j| {
                let mut h = (tok as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (pos as u64).wrapping_mul(0xbf58_476d);
                h ^= (j as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
                h = (h ^ (h >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                ((h >> 40) % 1000) as f32 / 250.0
            })
            .collect()
    }

    type CallLog = Arc<std::sync::Mutex<Vec<Vec<(usize, bool)>>>>;

    struct NoisyMock {
        info: BackendInfo,
        delay: std::time::Duration,
        mixed: bool,
        spec: bool,
        calls: CallLog,
        verify_calls: Arc<AtomicU64>,
    }

    impl NoisyMock {
        fn new(delay_ms: u64, mixed: bool, spec: bool) -> Self {
            Self {
                info: BackendInfo { num_kv_blocks: 1024, block_size: 16, vocab: 64, max_context: 4096 },
                delay: std::time::Duration::from_millis(delay_ms),
                mixed,
                spec,
                calls: Default::default(),
                verify_calls: Default::default(),
            }
        }
    }

    impl Backend for NoisyMock {
        fn info(&self) -> BackendInfo {
            self.info
        }
        fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
            std::thread::sleep(self.delay);
            self.calls.lock().unwrap().push(items.iter().map(|i| (i.tokens.len(), i.need_logits)).collect());
            for it in items {
                assert!(it.tokens.iter().all(|&t| t != PLACEHOLDER), "placeholder reached the backend");
            }
            Ok(items
                .iter()
                .filter(|i| i.need_logits)
                .map(|i| noisy_row(*i.tokens.last().unwrap(), i.start_pos + i.tokens.len() - 1, self.info.vocab))
                .collect())
        }
        fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
            Ok(vec![])
        }
        fn mixed_batch(&self) -> bool {
            self.mixed
        }
        fn propose_draft(&mut self, _seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
            if !self.spec {
                return Ok(vec![]);
            }
            // Greedy guesses from the target itself (always right under greedy, partially under sampling).
            let (mut cur, mut pos) = (*tokens.last().unwrap(), tokens.len() - 1);
            Ok((0..max_draft)
                .map(|_| {
                    cur = crate::sampler::argmax(&noisy_row(cur, pos, self.info.vocab));
                    pos += 1;
                    cur
                })
                .collect())
        }
        fn batched_verify(&self) -> bool {
            self.spec
        }
        fn verify_batch(&mut self, items: &[ForwardItem], greedy: bool) -> Result<Vec<Vec<StepLogits>>> {
            self.verify_calls.fetch_add(1, Ordering::Relaxed);
            verify_each(self, items, greedy)
        }
    }

    /// `NoisyMock` that serves `forward_step_sampled` rows from the CPU reference of the device
    /// reduction (Gumbel noise from the row's seed), counting candidate rows.
    struct DeviceMock(NoisyMock, Arc<AtomicU64>);

    impl Backend for DeviceMock {
        fn info(&self) -> BackendInfo {
            self.0.info
        }
        fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
            self.0.forward(items)
        }
        fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
            self.0.embed(inputs)
        }
        fn mixed_batch(&self) -> bool {
            self.0.mixed
        }
        fn device_sampling(&self) -> bool {
            true
        }
        fn forward_step_sampled(
            &mut self,
            items: &[ForwardItem],
            fast_greedy: &[bool],
            sampling: &[Option<DeviceSampling>],
        ) -> Result<Vec<StepOutput>> {
            let rows = self.forward_step(items, fast_greedy)?;
            let live: Vec<Option<DeviceSampling>> =
                items.iter().zip(sampling).filter(|(i, _)| i.need_logits).map(|(_, s)| *s).collect();
            Ok(rows
                .into_iter()
                .zip(live)
                .map(|(row, rs)| match (row, rs) {
                    (StepLogits::Full(r), Some(rs)) => {
                        let mut g = Rng::new(rs.seed);
                        let c = crate::device_sample::reference_candidates(&r, rs.inv_temperature(), 16, |_| {
                            let u = ((g.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
                            (-(-u.ln()).ln()) as f32
                        });
                        if crate::device_sample::plan(&c, &rs).is_some() {
                            self.1.fetch_add(1, Ordering::Relaxed);
                            StepOutput::Candidates(Box::new(c))
                        } else {
                            StepOutput::Logits(StepLogits::Full(r))
                        }
                    }
                    (row, _) => StepOutput::Logits(row),
                })
                .collect())
        }
    }

    /// Device sampling through the engine: sync and async (overlap worker) paths request the same
    /// seeds and consume candidates identically, so seeded streams match; penalized rows stay on
    /// the full-logits path.
    #[tokio::test]
    async fn device_sampling_sync_matches_async() {
        let base = EngineOptions { max_batch_tokens: 64, max_seqs: 8, ..Default::default() };
        let used = Arc::new(AtomicU64::new(0));
        let sync = spawn(Box::new(DeviceMock(NoisyMock::new(0, false, false), used.clone())), base, "dev-sync");
        let want = run_all(&sync, mixed_requests()).await;
        assert!(used.load(Ordering::Relaxed) > 0, "no row was served from candidates");
        let used2 = Arc::new(AtomicU64::new(0));
        let h = spawn(
            Box::new(DeviceMock(NoisyMock::new(1, false, false), used2.clone())),
            EngineOptions { async_scheduling: true, ..base },
            "dev-async",
        );
        let got = run_all(&h, mixed_requests()).await;
        assert_eq!(got, want, "async device sampling changed outputs");
        assert!(used2.load(Ordering::Relaxed) > 0);
    }

    fn mixed_requests() -> Vec<GenRequest> {
        let params = [
            SamplingParams { temperature: 0.0, ..Default::default() },
            SamplingParams { temperature: 1.0, seed: Some(1), ..Default::default() },
            SamplingParams { temperature: 0.7, top_p: 0.9, seed: Some(2), ..Default::default() },
            SamplingParams { temperature: 1.0, presence_penalty: 0.8, seed: Some(3), ..Default::default() },
            SamplingParams { temperature: 1.0, top_logprobs: 2, seed: Some(4), ..Default::default() },
            SamplingParams { temperature: 0.9, top_k: 8, repetition_penalty: 1.2, seed: Some(5), ..Default::default() },
        ];
        params
            .into_iter()
            .enumerate()
            .map(|(i, p)| GenRequest {
                tenant: "t".into(),
                prompt: (0..(3 + 5 * i as u32)).map(|x| (x * 7 + i as u32) % 64).collect(),
                params: p,
                max_tokens: 10 + 4 * i,
                stop_token_ids: if i % 2 == 0 { vec![7, 13, 21, 33, 42] } else { vec![] },
                grammar: None,
                vocab_pieces: None,
                special_mask: None,
                embed_overrides: vec![],
            })
            .collect()
    }

    /// Run every request concurrently; returns each stream's tokens (checked against `Done`).
    async fn run_all(h: &EngineHandle, reqs: Vec<GenRequest>) -> Vec<Vec<u32>> {
        let rxs: Vec<_> = reqs.into_iter().map(|r| h.generate(r)).collect();
        let mut out = vec![];
        for mut rx in rxs {
            let mut toks = vec![];
            loop {
                match rx.recv().await.expect("stream ended without Done") {
                    GenEvent::Token { id, .. } => toks.push(id),
                    GenEvent::Done { completion_tokens, .. } => {
                        assert_eq!(completion_tokens, toks.len(), "Done count != streamed tokens");
                        break;
                    }
                    GenEvent::Error(e) => panic!("{e}"),
                }
            }
            out.push(toks);
        }
        out
    }

    /// Overlap scheduling: identical streams to the synchronous engine (greedy, sampled, penalties,
    /// logprobs, stop tokens, length limits) while the GPU worker always has the next batch queued.
    #[tokio::test]
    async fn async_scheduling_matches_sync_and_keeps_one_batch_in_flight() {
        let base = EngineOptions { max_batch_tokens: 64, max_seqs: 8, ..Default::default() };
        let sync = spawn(Box::new(NoisyMock::new(0, false, false)), base, "sync");
        let want = run_all(&sync, mixed_requests()).await;
        let stopped = want.iter().enumerate().filter(|(i, t)| t.len() < 10 + 4 * i).count();
        assert!(stopped > 0 && stopped < want.len(), "want a mix of stop-token and length finishes: {want:?}");
        for mixed in [false, true] {
            let h = spawn(
                Box::new(NoisyMock::new(2, mixed, false)),
                EngineOptions { async_scheduling: true, ..base },
                "async",
            );
            let got = run_all(&h, mixed_requests()).await;
            assert_eq!(got, want, "async scheduling changed outputs (mixed={mixed})");
            let async_steps = h.stats.async_steps.load(Ordering::Relaxed);
            let overlapped = h.stats.overlap_steps.load(Ordering::Relaxed);
            assert!(async_steps > 10, "pipelined path not used: {async_steps}");
            // With a 2 ms forward, the engine always queues step N+1 before step N finishes.
            assert!(overlapped * 10 >= async_steps * 7, "overlap kept {overlapped}/{async_steps} steps in flight");
            // A second wave after the pipeline drained (idle -> busy transition).
            let again = run_all(&h, mixed_requests()).await;
            assert_eq!(again, want);
        }
    }

    /// `Backend::mixed_batch`: a decode row and a prefill chunk share one `forward_step`.
    #[tokio::test]
    async fn mixed_batch_hook_runs_decode_and_prefill_in_one_forward() {
        for async_scheduling in [false, true] {
            let be = NoisyMock::new(2, true, false);
            let calls = be.calls.clone();
            let h = spawn(
                Box::new(be),
                EngineOptions { max_batch_tokens: 64, max_seqs: 8, async_scheduling, ..Default::default() },
                "mixed",
            );
            let mut reqs = mixed_requests();
            let long = reqs.remove(5);
            let mut rx = h.generate(reqs.remove(0));
            assert!(matches!(rx.recv().await, Some(GenEvent::Token { .. })));
            let got = run_all(&h, vec![long]).await;
            assert!(!got[0].is_empty());
            while let Some(ev) = rx.recv().await {
                if matches!(ev, GenEvent::Done { .. }) {
                    break;
                }
            }
            let log = calls.lock().unwrap();
            assert!(
                log.iter().any(|c| c.iter().any(|&(n, l)| n == 1 && l) && c.iter().any(|&(n, _)| n > 1)),
                "no forward carried both a decode row and a prefill chunk (async={async_scheduling})"
            );
        }
    }

    /// vLLM V1-style batched spec decode inside the step (`spec_in_step`), alone and mixed with
    /// async scheduling (pipelined above `spec_max_batch`, synchronous spec rounds below it):
    /// streams are identical to non-speculative decoding at greedy and sampled temperatures.
    #[tokio::test]
    async fn batched_spec_in_step_is_lossless() {
        let base = EngineOptions { max_batch_tokens: 128, max_seqs: 8, ..Default::default() };
        let plain = spawn(Box::new(NoisyMock::new(0, false, false)), base, "plain");
        let want = run_all(&plain, mixed_requests()).await;
        for (async_scheduling, spec_max_batch) in [(false, 8), (true, 3)] {
            let be = NoisyMock::new(1, false, true);
            let verify_calls = be.verify_calls.clone();
            let h = spawn(
                Box::new(be),
                EngineOptions { model_spec_tokens: 3, spec_in_step: true, spec_max_batch, async_scheduling, ..base },
                "spec",
            );
            let got = run_all(&h, mixed_requests()).await;
            assert_eq!(got, want, "speculative decoding changed outputs (async={async_scheduling})");
            assert!(verify_calls.load(Ordering::Relaxed) > 0, "batched verify never ran");
            let drafted = h.stats.spec_drafted.load(Ordering::Relaxed);
            let accepted = h.stats.spec_accepted.load(Ordering::Relaxed);
            assert!(drafted > 0 && accepted > 0 && accepted <= drafted, "drafted {drafted} accepted {accepted}");
            if async_scheduling {
                assert!(h.stats.async_steps.load(Ordering::Relaxed) > 0, "never pipelined above spec_max_batch");
            }
        }
    }

    struct CycleMock {
        info: BackendInfo,
        verify_calls: Arc<std::sync::atomic::AtomicUsize>,
        batched: bool,
    }

    impl CycleMock {
        fn new(batched: bool) -> Self {
            Self {
                info: BackendInfo { vocab: 1024, max_context: 512, block_size: 16, num_kv_blocks: 64 },
                verify_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                batched,
            }
        }

        fn next_tok(tok: u32) -> u32 {
            // Three independent period-8 cycles (100..108, 200..208, 300..308); decoy 999 drops into 100.
            let base = (tok / 100) * 100;
            if matches!(base, 100 | 200 | 300) && (tok - base) < 8 {
                base + ((tok - base + 1) % 8)
            } else {
                (tok + 1) % 1024
            }
        }
    }

    impl Backend for CycleMock {
        fn info(&self) -> BackendInfo {
            self.info
        }
        fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
            let mut out = Vec::new();
            for it in items {
                if !it.need_logits {
                    continue;
                }
                let mut logits = vec![0.0f32; self.info.vocab];
                logits[Self::next_tok(*it.tokens.last().unwrap()) as usize] = 20.0;
                out.push(logits);
            }
            Ok(out)
        }
        fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
            Ok(inputs.iter().map(|_| vec![0.0; 8]).collect())
        }
        fn verify_draft(
            &mut self,
            _seq: SeqId,
            _start_pos: usize,
            tokens: &[u32],
            _block_table: &[u32],
        ) -> Result<Vec<Vec<f32>>> {
            self.verify_calls.fetch_add(1, Ordering::Relaxed);
            Ok(tokens
                .iter()
                .map(|&t| {
                    let mut row = vec![0.0f32; self.info.vocab];
                    row[Self::next_tok(t) as usize] = 20.0;
                    row
                })
                .collect())
        }
        fn batched_verify(&self) -> bool {
            self.batched
        }
        fn verify_batch(&mut self, items: &[ForwardItem], greedy: bool) -> Result<Vec<Vec<StepLogits>>> {
            self.verify_calls.fetch_add(1, Ordering::Relaxed);
            verify_each(self, items, greedy)
        }
    }

    fn greedy_req(prompt: Vec<u32>, max_tokens: usize) -> GenRequest {
        GenRequest {
            tenant: "t".into(),
            prompt,
            params: SamplingParams { temperature: 0.0, ..Default::default() },
            max_tokens,
            stop_token_ids: vec![],
            grammar: None,
            vocab_pieces: None,
            special_mask: None,
            embed_overrides: vec![],
        }
    }

    #[tokio::test]
    async fn suffix_drafter_b1_greedy_is_lossless_and_resets_across_seqs() {
        // Contains a decoy continuation [100,101,102,103 -> 999] to force partial/mismatch rollback
        // followed by a true period-8 cycle that SuffixDrafter must accept cleanly.
        let p1 = vec![100, 101, 102, 103, 999, 100, 101, 102, 103];
        let p2 = vec![200, 201, 202, 203, 204, 205, 200, 201, 202];
        let base = EngineOptions { max_batch_tokens: 128, max_seqs: 4, ..Default::default() };

        let plain = spawn_inner(Box::new(CycleMock::new(false)), base, "suffix-plain", Some(false));
        let want1 = run_all(&plain, vec![greedy_req(p1.clone(), 32)]).await;
        let want2 = run_all(&plain, vec![greedy_req(p2.clone(), 32)]).await;

        for enabled in [false, true] {
            let be = CycleMock::new(false);
            let verify_calls = be.verify_calls.clone();
            let h = spawn_inner(
                Box::new(be),
                EngineOptions { ngram_spec_tokens: 4, model_spec_tokens: 0, ..base },
                "suffix-b1",
                Some(enabled),
            );
            let got1 = run_all(&h, vec![greedy_req(p1.clone(), 32)]).await;
            let got2 = run_all(&h, vec![greedy_req(p2.clone(), 32)]).await;
            assert_eq!(got1, want1, "seq1 mismatch with suffix_draft={enabled}");
            assert_eq!(got2, want2, "seq2 mismatch with suffix_draft={enabled}");
            assert!(verify_calls.load(Ordering::Relaxed) > 0, "verify never ran (enabled={enabled})");
            let drafted = h.stats.spec_drafted.load(Ordering::Relaxed);
            let accepted = h.stats.spec_accepted.load(Ordering::Relaxed);
            assert!(drafted > 0 && accepted > 0 && accepted <= drafted, "drafted={drafted} accepted={accepted}");
        }
    }

    #[tokio::test]
    async fn suffix_drafter_spec_in_step_batched_is_lossless() {
        let reqs = || {
            vec![
                greedy_req(vec![100, 101, 102, 103, 999, 100, 101, 102, 103], 32),
                greedy_req(vec![200, 201, 202, 203, 204, 205, 200, 201, 202], 32),
                greedy_req(vec![300, 301, 302, 303, 304, 305, 300, 301, 302], 32),
            ]
        };
        let base = EngineOptions { max_batch_tokens: 128, max_seqs: 8, ..Default::default() };

        let plain = spawn_inner(Box::new(CycleMock::new(true)), base, "suffix-batch-plain", Some(false));
        let want = run_all(&plain, reqs()).await;

        for enabled in [false, true] {
            let be = CycleMock::new(true);
            let verify_calls = be.verify_calls.clone();
            let h = spawn_inner(
                Box::new(be),
                EngineOptions {
                    ngram_spec_tokens: 4,
                    model_spec_tokens: 0,
                    spec_in_step: true,
                    spec_max_batch: 8,
                    ..base
                },
                "suffix-batch",
                Some(enabled),
            );
            let got = run_all(&h, reqs()).await;
            assert_eq!(got, want, "batched spec mismatch with suffix_draft={enabled}");
            assert!(verify_calls.load(Ordering::Relaxed) > 0, "verify_batch never ran (enabled={enabled})");
            let drafted = h.stats.spec_drafted.load(Ordering::Relaxed);
            let accepted = h.stats.spec_accepted.load(Ordering::Relaxed);
            assert!(drafted > 0 && accepted > 0 && accepted <= drafted, "drafted={drafted} accepted={accepted}");
        }
    }

    #[test]
    fn shared_suffix_drafter_switches_seqs_and_respects_disable() {
        let mut s = SharedSuffixDrafter::new(true);
        let a = vec![10, 11, 12, 13, 14, 15, 10, 11, 12];
        assert_eq!(s.draft(1, &a, 3), vec![13, 14, 15]);
        assert_eq!(s.active_seq, Some(1));

        // Switching to a different sequence with no self-repetition must NOT leak seq 1's tokens.
        let b = vec![1, 2, 3, 10, 11, 12];
        assert!(s.draft(2, &b, 3).is_empty());
        assert_eq!(s.active_seq, Some(2));

        // Disabled mode falls back cleanly to ngram.rs without allocating SuffixDrafter.
        let mut off = SharedSuffixDrafter::new(false);
        assert_eq!(off.draft(1, &a, 3), vec![13, 14, 15]);
        assert!(off.drafter.is_none());
    }
}
