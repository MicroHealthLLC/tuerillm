//! Generation pipeline: tokens from the engine → streaming detokenizer → stop-string
//! matcher → model-specific output parser → OpenAI deltas.

use std::sync::Arc;

use tllm_core::engine::{FinishReason, GenEvent, GenRequest};
use tllm_core::grammar::GrammarConstraint;
use tllm_core::sampler::SamplingParams;
use tllm_core::tokenizer::StreamDecoder;
use tllm_core::toolparse::{parser_for_prompt, prompt_opens_think, Delta};
use tokio::sync::mpsc;

use crate::ModelRuntime;

#[derive(Debug, Clone)]
pub enum Out {
    Delta(Delta),
    Logprob { token: String, logprob: f32, top: Vec<(String, f32)> },
    Done(Usage, &'static str),
    Error(String),
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub cached_tokens: usize,
}

pub struct GenSpec {
    pub tenant: Arc<str>,
    pub prompt: Vec<u32>,
    pub params: SamplingParams,
    pub max_tokens: usize,
    pub stop: Vec<String>,
    pub ignore_eos: bool,
    pub tools: Option<serde_json::Value>,
    pub grammar: Option<GrammarConstraint>,
    pub embed_overrides: Vec<(usize, Arc<Vec<f32>>)>,
    /// Effective recurrent loop count (request value or server default); `None` = backend default.
    pub loops: Option<u32>,
    /// Raw text mode (/v1/completions): no tool/reasoning parsing.
    pub raw: bool,
}

/// Start a generation; returns a channel of OpenAI-level events.
pub fn start(model: &Arc<ModelRuntime>, spec: GenSpec) -> mpsc::UnboundedReceiver<Out> {
    let (tx, rx) = mpsc::unbounded_channel();
    let engine = model.pick_replica();
    let has_grammar = spec.grammar.is_some();
    let prompt_tokens = spec.prompt.len();
    // Templates that end the generation prompt with `<think>` (Qwen3.x, Nemotron-H) start the reply inside reasoning.
    let think_open = {
        let tail = &spec.prompt[spec.prompt.len().saturating_sub(4)..];
        !spec.raw && prompt_opens_think(&model.tokenizer.decode(tail, false))
    };
    let want_logprobs = spec.params.logprobs;
    let ignore_eos = spec.ignore_eos;
    let stop_token_ids = if ignore_eos { Vec::new() } else { model.stop_ids.clone() };
    let mut params = spec.params;
    if spec.loops.is_some() {
        params.loops = spec.loops;
    }
    let mut events = engine.generate(GenRequest {
        tenant: spec.tenant,
        prompt: spec.prompt,
        params,
        max_tokens: spec.max_tokens,
        stop_token_ids,
        grammar: spec.grammar,
        vocab_pieces: has_grammar.then(|| model.grammar_pieces.clone()),
        special_mask: has_grammar.then(|| model.special_mask.clone()),
        embed_overrides: spec.embed_overrides,
    });
    let model = model.clone();
    tokio::spawn(async move {
        let tok = &model.tokenizer;
        let mut dec = StreamDecoder::default();
        let mut parser = (!spec.raw).then(|| parser_for_prompt(&model.arch, spec.tools.as_ref(), think_open));
        let mut stops = StopMatcher::new(spec.stop);
        let mut saw_tool = false;
        let mut emitted_tokens = 0usize;
        let emit = |tx: &mpsc::UnboundedSender<Out>,
                    parser: &mut Option<Box<dyn tllm_core::toolparse::OutputParser>>,
                    text: &str,
                    saw_tool: &mut bool| {
            match parser {
                Some(p) => {
                    for d in p.push(text) {
                        if matches!(d, Delta::ToolCall { .. }) {
                            *saw_tool = true;
                        }
                        let _ = tx.send(Out::Delta(d));
                    }
                }
                None => {
                    if !text.is_empty() {
                        let _ = tx.send(Out::Delta(Delta::Content(text.to_string())));
                    }
                }
            }
        };
        while let Some(ev) = events.recv().await {
            match ev {
                GenEvent::Token { id, logprob, top } => {
                    // Stop/EOS tokens end the stream and are not shown unless `ignore_eos` is enabled.
                    if !ignore_eos && model.stop_ids.contains(&id) {
                        continue;
                    }
                    emitted_tokens += 1;
                    if want_logprobs || !top.is_empty() {
                        let _ = tx.send(Out::Logprob {
                            token: tok.decode(&[id], false),
                            logprob,
                            top: top.iter().map(|&(t, l)| (tok.decode(&[t], false), l)).collect(),
                        });
                    }
                    let mut text = dec.push(tok, id);
                    if ignore_eos && model.stop_ids.contains(&id) && text.is_empty() {
                        text.push(' ');
                    }
                    let (safe, hit) = stops.push(&text);
                    emit(&tx, &mut parser, &safe, &mut saw_tool);
                    if hit {
                        drop(events);
                        let usage = Usage {
                            prompt_tokens,
                            completion_tokens: emitted_tokens,
                            total_tokens: prompt_tokens + emitted_tokens,
                            cached_tokens: 0,
                        };
                        finish(&tx, &mut parser, &mut saw_tool, usage, "stop");
                        return;
                    }
                }
                GenEvent::Done { reason, prompt_tokens, completion_tokens, cached_tokens } => {
                    let tail = dec.flush();
                    let (safe, _) = stops.push(&tail);
                    emit(&tx, &mut parser, &safe, &mut saw_tool);
                    let rest = stops.flush();
                    emit(&tx, &mut parser, &rest, &mut saw_tool);
                    let usage = Usage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens + completion_tokens,
                        cached_tokens,
                    };
                    let r = match reason {
                        FinishReason::Stop => "stop",
                        FinishReason::Length => "length",
                        FinishReason::Cancelled => "stop",
                    };
                    finish(&tx, &mut parser, &mut saw_tool, usage, r);
                    return;
                }
                GenEvent::Error(e) => {
                    let _ = tx.send(Out::Error(e));
                    return;
                }
            }
        }
    });
    rx
}

fn finish(
    tx: &mpsc::UnboundedSender<Out>,
    parser: &mut Option<Box<dyn tllm_core::toolparse::OutputParser>>,
    saw_tool: &mut bool,
    usage: Usage,
    reason: &'static str,
) {
    if let Some(p) = parser {
        for d in p.finish() {
            if matches!(d, Delta::ToolCall { .. }) {
                *saw_tool = true;
            }
            let _ = tx.send(Out::Delta(d));
        }
    }
    let reason = if *saw_tool && reason == "stop" { "tool_calls" } else { reason };
    let _ = tx.send(Out::Done(usage, reason));
}

/// Holds back text that could be the start of a stop string.
pub struct StopMatcher {
    stops: Vec<String>,
    buf: String,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        Self { stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), buf: String::new() }
    }
    /// Returns (text safe to emit, whether a stop string was hit).
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        self.buf.push_str(text);
        if let Some(p) = self.stops.iter().filter_map(|s| self.buf.find(s.as_str())).min() {
            let out = self.buf[..p].to_string();
            self.buf.clear();
            return (out, true);
        }
        let mut hold = 0;
        for s in &self.stops {
            for l in (1..s.len()).rev() {
                if l <= self.buf.len()
                    && self.buf.is_char_boundary(self.buf.len() - l)
                    && s.starts_with(&self.buf[self.buf.len() - l..])
                {
                    hold = hold.max(l);
                    break;
                }
            }
        }
        let cut = self.buf.len() - hold;
        let out = self.buf[..cut].to_string();
        self.buf.drain(..cut);
        (out, false)
    }
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_strings_across_chunks() {
        let mut m = StopMatcher::new(vec!["END".into()]);
        let (a, h1) = m.push("hello E");
        let (b, h2) = m.push("N");
        let (c, h3) = m.push("D tail");
        assert_eq!((a.as_str(), h1, b.as_str(), h2, c.as_str(), h3), ("hello ", false, "", false, "", true));
        let mut m = StopMatcher::new(vec!["END".into()]);
        let (a, _) = m.push("hello E");
        let (b, _) = m.push("x");
        assert_eq!(a + &b + &m.flush(), "hello Ex");
    }
}
