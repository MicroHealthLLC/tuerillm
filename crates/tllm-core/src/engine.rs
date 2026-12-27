//! The engine loop: one OS thread per model replica drives scheduler → backend →
//! sampler, while async HTTP handlers talk to it over channels. Keeping the hot loop on
//! a dedicated thread (not a tokio task) means GPU launches never wait behind HTTP work.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::Result;
use tokio::sync::{mpsc, oneshot};

use crate::grammar::GrammarConstraint;
use crate::kv::{BlockManager, SeqId};
use crate::ngram::propose_ngram;
use crate::sampler::{sample, Rng, Sampled, SamplingParams};
use crate::scheduler::{NewSeq, SchedConfig, SchedulePolicy, Scheduler};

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
    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>>;
    /// Propose up to `max_draft` candidate future tokens using a model-native draft (`DFlash` / `MTP`).
    fn propose_draft(&mut self, _seq: SeqId, _tokens: &[u32], _max_draft: usize) -> Result<Vec<u32>> {
        Ok(vec![])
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
            "step-profile: {} steps in {:.0} ms | decode {} steps avg B={:.1} {:.2} ms/step ({:.0} tok/s) | prefill {} steps {:.0} tok/step {:.2} ms/step ({:.0} tok/s) | emit+sample {:.2} ms/step ({} sampled)",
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
            self.emit_ms / self.steps.max(1) as f64,
            self.sampled,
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
pub fn spawn(mut backend: Box<dyn Backend>, opts: EngineOptions, name: &str) -> EngineHandle {
    let info = backend.info();
    let (tx, rx) = std::sync::mpsc::channel::<Cmd>();
    let stats = Arc::new(EngineStats::default());
    let st = stats.clone();
    std::thread::Builder::new()
        .name(format!("tllm-engine-{name}"))
        .spawn(move || {
            let max_spec_cfg = opts.ngram_spec_tokens.max(opts.model_spec_tokens);
            // `TLLM_SPEC_MAX_BATCH` overrides `opts.spec_max_batch`: largest decode batch that runs
            // batched speculative rounds; above it the batch is compute-heavy enough that plain decode wins.
            let spec_max_batch: usize = std::env::var("TLLM_SPEC_MAX_BATCH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(opts.spec_max_batch);
            let kv = BlockManager::new(info.num_kv_blocks, info.block_size, opts.prefix_cache);
            let mut sched = Scheduler::new(
                SchedConfig {
                    max_batch_tokens: opts.max_batch_tokens,
                    max_seqs: opts.max_seqs,
                    spec_tokens: max_spec_cfg,
                    enable_mixed_chunk: opts.enable_mixed_chunk,
                    policy: opts.schedule_policy,
                },
                kv,
            );
            let mut seqs: HashMap<SeqId, SeqCtx> = HashMap::new();
            let next_id = AtomicU64::new(1);
            let mut pending_cmd: Option<Cmd> = None;
            let prof_every: u64 = std::env::var("TLLM_STEP_PROFILE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            let mut prof = StepProfile::default();
            loop {
                // Block only when idle.
                let first = if let Some(c) = pending_cmd.take() {
                    Some(c)
                } else if sched.has_work() {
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
                            });
                            let seed = req
                                .params
                                .seed
                                .unwrap_or_else(|| id ^ 0x5eed_u64.wrapping_mul(std::process::id() as u64));
                            let grammar = req.grammar.clone();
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
                let step = sched.schedule();
                for &ev in &step.preempted {
                    backend.release(ev);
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
                let mut decode_items = Vec::with_capacity(step.decode.len());
                let mut decode_greedy = Vec::with_capacity(step.decode.len());
                for &id in &step.decode {
                    let c = &seqs[&id];
                    let it = ForwardItem {
                        seq: id,
                        tokens: vec![*c.tokens.last().unwrap()],
                        start_pos: c.tokens.len() - 1,
                        block_table: sched.kv.block_table(id).unwrap_or(&[]).to_vec(),
                        need_logits: true,
                        embed_overrides: vec![],
                    };
                    decode_greedy.push(is_fast_greedy(it.need_logits, c));
                    decode_items.push(it);
                }
                let mut prefill_items = Vec::with_capacity(step.prefill.len());
                let mut prefill_greedy = Vec::with_capacity(step.prefill.len());
                for ch in &step.prefill {
                    let c = seqs.get_mut(&ch.seq).unwrap();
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
                    prefill_greedy.push(is_fast_greedy(it.need_logits, c));
                    prefill_items.push(it);
                }
                let mut ran_step = false;
                let t_dec = std::time::Instant::now();
                let decode_logits = if !decode_items.is_empty() {
                    match backend.forward_step(&decode_items, &decode_greedy) {
                        Ok(l) => {
                            ran_step = true;
                            l
                        }
                        Err(e) => {
                            tracing::error!("decode forward failed: {e:#}");
                            for it in &decode_items {
                                if let Some(c) = seqs.remove(&it.seq) {
                                    let _ = c.tx.send(GenEvent::Error(format!("inference error: {e}")));
                                }
                                sched.finish(it.seq);
                                backend.release(it.seq);
                            }
                            exit_on_sticky_device_error("forward", &e);
                            Vec::new()
                        }
                    }
                } else {
                    Vec::new()
                };
                let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
                let t_pre = std::time::Instant::now();
                let prefill_logits = if !prefill_items.is_empty() {
                    match backend.forward_step(&prefill_items, &prefill_greedy) {
                        Ok(l) => {
                            ran_step = true;
                            for ch in &step.prefill {
                                sched.prefill_done(ch);
                                st.prompt_tokens.fetch_add(ch.len as u64, Ordering::Relaxed);
                            }
                            l
                        }
                        Err(e) => {
                            tracing::error!("prefill forward failed: {e:#}");
                            for it in &prefill_items {
                                if let Some(c) = seqs.remove(&it.seq) {
                                    let _ = c.tx.send(GenEvent::Error(format!("inference error: {e}")));
                                }
                                sched.finish(it.seq);
                                backend.release(it.seq);
                            }
                            exit_on_sticky_device_error("forward", &e);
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
                let n_dec = decode_items.len();
                let n_pre_tok: usize = prefill_items.iter().map(|i| i.tokens.len()).sum();
                let n_sampled = decode_greedy.iter().chain(prefill_greedy.iter()).filter(|&&g| !g).count();
                st.steps.fetch_add(1, Ordering::Relaxed);
                let emitted_pairs = decode_items
                    .iter()
                    .filter(|i| i.need_logits)
                    .zip(decode_logits)
                    .chain(prefill_items.iter().filter(|i| i.need_logits).zip(prefill_logits));
                for (it, step_out) in emitted_pairs {
                    let Some(c) = seqs.get_mut(&it.seq) else { continue };
                    let s = match step_out {
                        StepLogits::GreedyToken(tok) => Sampled { token: tok, logprob: 0.0, top: vec![] },
                        StepLogits::Full(mut row) => {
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
                            backend
                                .propose_draft(it.seq, &c.tokens, opts.model_spec_tokens.min(rem_budget))
                                .unwrap_or_default()
                        } else {
                            vec![]
                        };
                        if draft.is_empty() && opts.ngram_spec_tokens > 0 {
                            draft = propose_ngram(&c.tokens, opts.ngram_spec_tokens.min(rem_budget));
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
                            match backend.verify_draft_greedy(it.seq, base_len - 1, &verify_in, &btable) {
                                Ok(v_toks) if v_toks.len() == verify_in.len() => {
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
                                    c.spec_k = if opts.fixed_spec_block {
                                        max_spec_cfg
                                    } else {
                                        next_spec_k(c.spec_k, draft.len(), accepted, max_spec_cfg)
                                    };
                                    st.spec_drafted.fetch_add(draft.len() as u64, Ordering::Relaxed);
                                    st.spec_accepted.fetch_add(accepted as u64, Ordering::Relaxed);
                                    backend.truncate_seq(it.seq, c.tokens.len() - 1);
                                    stop = c.tokens.last().is_some_and(|t| c.req.stop_token_ids.contains(t));
                                    spec_rounds += 1;
                                }
                                other => {
                                    if let Err(e) = &other {
                                        exit_on_sticky_device_error("verify_draft", e);
                                    }
                                    let _ = sched.kv.truncate(it.seq, base_len);
                                    backend.truncate_seq(it.seq, base_len - 1);
                                    break;
                                }
                            }
                        } else {
                            match backend.verify_draft(it.seq, base_len - 1, &verify_in, &btable) {
                                Ok(mut v_rows) if v_rows.len() == verify_in.len() => {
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
                                    c.spec_k = if opts.fixed_spec_block {
                                        max_spec_cfg
                                    } else {
                                        next_spec_k(c.spec_k, draft.len(), accepted, max_spec_cfg)
                                    };
                                    st.spec_drafted.fetch_add(draft.len() as u64, Ordering::Relaxed);
                                    st.spec_accepted.fetch_add(accepted as u64, Ordering::Relaxed);
                                    backend.truncate_seq(it.seq, c.tokens.len() - 1);
                                    stop = c.tokens.last().is_some_and(|t| c.req.stop_token_ids.contains(t));
                                    spec_rounds += 1;
                                }
                                other => {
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
                    && backend.batched_verify()
                    && n_dec <= spec_max_batch
                    && max_spec_cfg > 0
                    && step.prefill.is_empty()
                    && sched.waiting() == 0
                    && sched.running() == n_dec
                    && decode_items.iter().all(|it| seqs.get(&it.seq).is_none_or(|c| c.grammar.is_none()));
                let mut spec_rounds = 0usize;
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
                    // Keep the pass inside one `m <= 64` batch.
                    let per_seq_cap = (64 / ids.len()).saturating_sub(1).max(1);
                    let mut items = Vec::with_capacity(ids.len());
                    let mut drafts: Vec<Vec<u32>> = Vec::with_capacity(ids.len());
                    let mut greedy = true;
                    for &id in &ids {
                        let c = seqs.get_mut(&id).unwrap();
                        let generated = c.tokens.len() - c.prompt_len;
                        let rem = c.req.max_tokens.saturating_sub(generated).min(c.spec_k.max(1)).min(per_seq_cap);
                        let mut draft = Vec::new();
                        if rem > 0 && !c.tx.is_closed() {
                            if opts.model_spec_tokens > 0 {
                                draft = backend
                                    .propose_draft(id, &c.tokens, opts.model_spec_tokens.min(rem))
                                    .unwrap_or_default();
                            }
                            if draft.is_empty() && opts.ngram_spec_tokens > 0 {
                                draft = propose_ngram(&c.tokens, opts.ngram_spec_tokens.min(rem));
                            }
                        }
                        if !draft.is_empty()
                            && (!sched.kv.can_append(id, draft.len()) || sched.kv.append(id, &draft).is_err())
                        {
                            draft.clear();
                        }
                        let mut toks = Vec::with_capacity(1 + draft.len());
                        toks.push(*c.tokens.last().unwrap());
                        toks.extend_from_slice(&draft);
                        greedy &= is_fast_greedy(true, c);
                        items.push(ForwardItem {
                            seq: id,
                            tokens: toks,
                            start_pos: c.tokens.len() - 1,
                            block_table: sched.kv.block_table(id).unwrap_or(&[]).to_vec(),
                            need_logits: true,
                            embed_overrides: vec![],
                        });
                        drafts.push(draft);
                    }
                    if drafts.iter().all(|d| d.is_empty()) {
                        break;
                    }
                    let rows = match backend.verify_batch(&items, greedy) {
                        Ok(r)
                            if r.len() == items.len()
                                && r.iter().zip(&items).all(|(r, it)| r.len() == it.tokens.len()) =>
                        {
                            r
                        }
                        other => {
                            if let Err(e) = &other {
                                tracing::warn!("batched verify failed: {e:#}");
                                exit_on_sticky_device_error("verify_batch", e);
                            }
                            for it in &items {
                                let base_len = it.start_pos + 1;
                                let _ = sched.kv.truncate(it.seq, base_len);
                                backend.truncate_seq(it.seq, base_len - 1);
                            }
                            break;
                        }
                    };
                    st.steps.fetch_add(1, Ordering::Relaxed);
                    for ((it, draft), item_rows) in items.iter().zip(&drafts).zip(rows) {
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
                        if all_matched
                            && (c.tokens.len() - c.prompt_len) < c.req.max_tokens
                            && sched.kv.can_append(it.seq, 1)
                        {
                            let bonus = take(c, item_rows.next().unwrap());
                            let _ =
                                c.tx.send(GenEvent::Token { id: bonus.token, logprob: bonus.logprob, top: bonus.top });
                            c.tokens.push(bonus.token);
                            emitted.push(bonus.token);
                            st.generated_tokens.fetch_add(1, Ordering::Relaxed);
                        }
                        let at_max = sched.sync_after_spec(it.seq, base_len, &emitted).unwrap_or(true);
                        if !draft.is_empty() {
                            let accepted = if all_matched { draft.len() } else { emitted.len().saturating_sub(1) };
                            c.spec_k = if opts.fixed_spec_block {
                                max_spec_cfg
                            } else {
                                next_spec_k(c.spec_k, draft.len(), accepted, max_spec_cfg)
                            };
                            st.spec_drafted.fetch_add(draft.len() as u64, Ordering::Relaxed);
                            st.spec_accepted.fetch_add(accepted as u64, Ordering::Relaxed);
                        }
                        backend.truncate_seq(it.seq, c.tokens.len() - 1);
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
                    spec_rounds += 1;
                }
                if prof_every > 0 {
                    prof.add(n_dec, dec_ms, n_pre_tok, pre_ms, n_sampled, t_emit.elapsed().as_secs_f64() * 1e3);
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

    #[test]
    fn adaptive_spec_k_grows_on_full_accept_and_shrinks_on_reject() {
        assert_eq!(super::next_spec_k(3, 3, 3, 15), 6);
        assert_eq!(super::next_spec_k(12, 12, 12, 15), 15);
        assert_eq!(super::next_spec_k(8, 8, 2, 15), 3);
        assert_eq!(super::next_spec_k(4, 4, 0, 15), 1);
        assert_eq!(super::next_spec_k(1, 1, 1, 1), 1);
    }
}
