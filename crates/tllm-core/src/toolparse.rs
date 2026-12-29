//! Streaming output parsers: turn raw model text (special tokens included) into
//! OpenAI-style content, reasoning, and tool-call deltas as tokens arrive.
//!
//! - NemoChonk (Mistral tokenizer v15): `[THINK]…[/THINK]`, `[TOOL_CALLS]name[ARGS]{json}`.
//! - Muse Glimmer: channel messages `<|start|>assistant to=RECIPIENT<|message|>…<|eom|>`;
//!   `to=self` is private reasoning, `to=commentary`/`to=user` are visible, and tool calls
//!   are `<atem:function_calls><atem:invoke name="…"><atem:parameter name="…">v</…>` blocks.
//!
//! Text that might be the start of a marker is held back until it can be classified,
//! so clients never see half a `[TOOL_CALLS]`.

use serde_json::{Map, Value};

#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Content(String),
    Reasoning(String),
    ToolCall { index: usize, id: String, name: String, arguments: String },
}

pub trait OutputParser: Send {
    fn push(&mut self, text: &str) -> Vec<Delta>;
    fn finish(&mut self) -> Vec<Delta>;
}

pub fn parser_for(arch: &crate::arch::Arch, tools: Option<&Value>) -> Box<dyn OutputParser> {
    parser_for_prompt(arch, tools, false)
}

/// Like [`parser_for`], told whether the rendered prompt already ended inside an open `<think>` block
/// (Qwen3.x / Nemotron-H templates end the generation prompt with `<think>`), so the model's first
/// tokens are reasoning that is closed by a bare `</think>`.
pub fn parser_for_prompt(arch: &crate::arch::Arch, tools: Option<&Value>, think_open: bool) -> Box<dyn OutputParser> {
    match arch {
        crate::arch::Arch::MuseGlimmer => Box::new(GlimmerParser::new(tools.cloned())),
        crate::arch::Arch::Gemma4 | crate::arch::Arch::Gemma => Box::new(GemmaParser::new(tools.cloned())),
        crate::arch::Arch::NemoChonk => Box::new(MistralParser::default()),
        crate::arch::Arch::Inkling2 => Box::new(InklingParser::default()),
        _ => Box::new(HermesQwenParser::new(tools.cloned(), think_open)),
    }
}

/// True when `prompt_tail` (the decoded end of the rendered prompt) leaves a `<think>` block open.
pub fn prompt_opens_think(prompt_tail: &str) -> bool {
    let t = prompt_tail.trim_end();
    t.ends_with(HQ_THINK)
}

fn call_id() -> String {
    format!("call_{}", uuid::Uuid::new_v4().simple().to_string().get(..24).unwrap_or("0"))
}

/// Find the earliest marker in `buf`. Returns (pos, marker index).
fn find_marker(buf: &str, markers: &[&str]) -> Option<(usize, usize)> {
    markers.iter().enumerate().filter_map(|(i, m)| buf.find(m).map(|p| (p, i))).min()
}

/// Length of the longest suffix of `buf` that is a proper prefix of some marker.
fn held_suffix(buf: &str, markers: &[&str]) -> usize {
    let mut best = 0;
    for m in markers {
        for l in (1..m.len()).rev() {
            if l <= buf.len() && buf.is_char_boundary(buf.len() - l) && m.starts_with(&buf[buf.len() - l..]) {
                best = best.max(l);
                break;
            }
        }
    }
    best
}

fn push_text(out: &mut Vec<Delta>, reasoning: bool, s: &str) {
    if s.is_empty() {
        return;
    }
    let d = if reasoning { Delta::Reasoning(s.into()) } else { Delta::Content(s.into()) };
    // Merge with previous delta of the same kind.
    match (out.last_mut(), &d) {
        (Some(Delta::Content(a)), Delta::Content(b)) | (Some(Delta::Reasoning(a)), Delta::Reasoning(b)) => {
            a.push_str(b)
        }
        _ => out.push(d),
    }
}

// ---------------------------------------------------------------- Mistral / NemoChonk

#[derive(Debug, Default, PartialEq)]
enum MState {
    #[default]
    Content,
    Think,
    ToolName,
    ToolArgs,
}

#[derive(Default)]
pub struct MistralParser {
    buf: String,
    state: MState,
    name: String,
    calls: usize,
}

const M_THINK: &str = "[THINK]";
const M_ENDTHINK: &str = "[/THINK]";
const M_CALLS: &str = "[TOOL_CALLS]";
const M_ARGS: &str = "[ARGS]";
const M_EOS: &str = "</s>";

impl MistralParser {
    fn run(&mut self, out: &mut Vec<Delta>, eof: bool) {
        loop {
            match self.state {
                MState::Content | MState::Think => {
                    let think = self.state == MState::Think;
                    let markers: &[&str] = if think { &[M_ENDTHINK, M_EOS] } else { &[M_THINK, M_CALLS, M_EOS] };
                    match find_marker(&self.buf, markers) {
                        Some((p, i)) => {
                            let text = self.buf[..p].to_string();
                            push_text(out, think, &text);
                            let m = markers[i];
                            self.buf.drain(..p + m.len());
                            self.state = match m {
                                M_THINK => MState::Think,
                                M_ENDTHINK => MState::Content,
                                M_CALLS => MState::ToolName,
                                _ => self.state_after_eos(),
                            };
                        }
                        None => {
                            let hold = if eof { 0 } else { held_suffix(&self.buf, markers) };
                            let cut = self.buf.len() - hold;
                            let text = self.buf[..cut].to_string();
                            push_text(out, think, &text);
                            self.buf.drain(..cut);
                            return;
                        }
                    }
                }
                MState::ToolName => match self.buf.find(M_ARGS) {
                    Some(p) => {
                        self.name = self.buf[..p].trim().to_string();
                        self.buf.drain(..p + M_ARGS.len());
                        self.state = MState::ToolArgs;
                    }
                    None => return,
                },
                MState::ToolArgs => {
                    let trimmed = self.buf.trim_start();
                    let lead = self.buf.len() - trimmed.len();
                    let mut it = serde_json::Deserializer::from_str(trimmed).into_iter::<Value>();
                    match it.next() {
                        Some(Ok(v)) => {
                            let end = lead + it.byte_offset();
                            out.push(Delta::ToolCall {
                                index: self.calls,
                                id: call_id(),
                                name: std::mem::take(&mut self.name),
                                arguments: v.to_string(),
                            });
                            self.calls += 1;
                            self.buf.drain(..end);
                            let rest = self.buf.trim_start();
                            if let Some(r) = rest.strip_prefix(M_CALLS) {
                                self.buf = r.to_string();
                                self.state = MState::ToolName;
                            } else {
                                self.state = MState::Content;
                            }
                        }
                        Some(Err(e)) if e.is_eof() && !eof => return,
                        Some(Err(_)) | None => {
                            if eof && !self.name.is_empty() {
                                // Malformed args: surface what we have so the client can see it.
                                out.push(Delta::ToolCall {
                                    index: self.calls,
                                    id: call_id(),
                                    name: std::mem::take(&mut self.name),
                                    arguments: self.buf.trim().to_string(),
                                });
                                self.calls += 1;
                                self.buf.clear();
                            }
                            return;
                        }
                    }
                }
            }
        }
    }

    fn state_after_eos(&self) -> MState {
        MState::Content
    }
}

impl OutputParser for MistralParser {
    fn push(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        let mut out = vec![];
        self.run(&mut out, false);
        out
    }
    fn finish(&mut self) -> Vec<Delta> {
        let mut out = vec![];
        self.run(&mut out, true);
        out
    }
}

// ---------------------------------------------------------------- Muse Glimmer

#[derive(Debug, PartialEq, Clone, Copy)]
enum GState {
    Header,
    Body { reasoning: bool },
    Calls,
}

pub struct GlimmerParser {
    buf: String,
    state: GState,
    calls: usize,
    tools: Option<Value>,
}

const G_START: &str = "<|start|>";
const G_MSG: &str = "<|message|>";
const G_ENDS: [&str; 4] = ["<|eom|>", "<|eot|>", "<|call|>", "<|end|>"];
const G_CALLS_OPEN: &str = "<atem:function_calls>";
const G_CALLS_CLOSE: &str = "</atem:function_calls>";

fn is_glimmer_role(w: &str) -> bool {
    matches!(w, "assistant" | "user" | "system" | "developer" | "tool")
}

fn is_valid_glimmer_header(raw: &str) -> bool {
    if raw.len() > 128 || raw.contains('\n') || G_ENDS.iter().any(|e| raw.contains(e)) {
        return false;
    }
    let trimmed = raw.trim_start_matches([' ', '\t', '\r']);
    let body = trimmed.strip_prefix(G_START).unwrap_or(trimmed);
    if body.contains(G_START) {
        return false;
    }
    body.split_whitespace().all(|w| is_glimmer_role(w) || w.contains('=') || w.starts_with("<|channel|>"))
}

fn is_glimmer_header_prefix(buf: &str) -> bool {
    if buf.len() > 128 || buf.contains('\n') || G_ENDS.iter().any(|e| buf.contains(e)) {
        return false;
    }
    let lead_ws = buf.bytes().take_while(|b| matches!(b, b' ' | b'\t' | b'\r')).count();
    let trimmed = &buf[lead_ws..];
    if trimmed.is_empty() {
        return lead_ws <= 2;
    }
    if G_START.starts_with(trimmed) || G_MSG.starts_with(trimmed) {
        return true;
    }
    let body = trimmed.strip_prefix(G_START).unwrap_or(trimmed);
    if body.is_empty() {
        return true;
    }
    // Strip a trailing partial `<|message|>` or `<|channel|>` prefix if present.
    let hold = held_suffix(body, &[G_MSG, "<|channel|>"]);
    let core = &body[..body.len() - hold];
    if core.is_empty() {
        return true;
    }
    let ends_ws = core.ends_with([' ', '\t', '\r']);
    let words: Vec<&str> = core.split_whitespace().collect();
    for (idx, &w) in words.iter().enumerate() {
        let is_last_partial = idx + 1 == words.len() && !ends_ws;
        let ok = if is_last_partial {
            is_glimmer_role(w)
                || w.contains('=')
                || w.starts_with("<|channel|>")
                || ["assistant", "user", "system", "developer", "tool", "to=", "channel=", "constrain=", "<|channel|>"]
                    .iter()
                    .any(|cand| cand.starts_with(w))
        } else {
            is_glimmer_role(w) || w.contains('=') || w.starts_with("<|channel|>")
        };
        if !ok {
            return false;
        }
    }
    true
}

impl GlimmerParser {
    pub fn new(tools: Option<Value>) -> Self {
        // Generation begins right after the template's "<|start|>assistant".
        Self { buf: String::new(), state: GState::Header, calls: 0, tools }
    }

    fn param_is_string(&self, func: &str, param: &str) -> bool {
        let Some(tools) = self.tools.as_ref().and_then(Value::as_array) else { return false };
        tools.iter().any(|t| {
            let f = t.get("function").unwrap_or(t);
            let fname = f.get("name").and_then(Value::as_str).unwrap_or("");
            (fname == func || func.ends_with(&format!(".{fname}")))
                && f.pointer(&format!("/parameters/properties/{param}/type")).and_then(Value::as_str) == Some("string")
        })
    }

    fn parse_calls(&mut self, block: &str, out: &mut Vec<Delta>) {
        let mut rest = block;
        while let Some(p) = rest.find("<atem:invoke name=\"") {
            rest = &rest[p + "<atem:invoke name=\"".len()..];
            let Some(q) = rest.find('"') else { break };
            let name = rest[..q].to_string();
            let end = rest.find("</atem:invoke>").unwrap_or(rest.len());
            let body = &rest[..end];
            let mut args = Map::new();
            let mut b = body;
            while let Some(pp) = b.find("<atem:parameter name=\"") {
                b = &b[pp + "<atem:parameter name=\"".len()..];
                let Some(q2) = b.find('"') else { break };
                let pname = b[..q2].to_string();
                let Some(gt) = b[q2..].find('>') else { break };
                let vstart = q2 + gt + 1;
                let vend = b[vstart..].find("</atem:parameter>").map(|e| vstart + e).unwrap_or(b.len());
                let raw = &b[vstart..vend];
                let v = if self.param_is_string(&name, &pname) {
                    Value::String(raw.to_string())
                } else {
                    serde_json::from_str::<Value>(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))
                };
                args.insert(pname, v);
                b = &b[vend..];
            }
            // Namespaced recipients ("functions.get_weather") map to the bare tool name
            // the client declared.
            let short = name.rsplit_once('.').map(|(_, s)| s.to_string()).unwrap_or(name.clone());
            let declared = self.tools.as_ref().and_then(Value::as_array).is_some_and(|ts| {
                ts.iter()
                    .any(|t| t.get("function").unwrap_or(t).get("name").and_then(Value::as_str) == Some(name.as_str()))
            });
            out.push(Delta::ToolCall {
                index: self.calls,
                id: call_id(),
                name: if declared { name } else { short },
                arguments: Value::Object(args).to_string(),
            });
            self.calls += 1;
            rest = &rest[end..];
        }
    }

    fn run(&mut self, out: &mut Vec<Delta>, eof: bool) {
        loop {
            match self.state {
                GState::Header => {
                    // Strip any unexpected leading end-of-message / end-of-turn markers (e.g. `ignore_eos = true`).
                    if let Some(&m) = G_ENDS.iter().find(|&&m| self.buf.starts_with(m)) {
                        self.buf.drain(..m.len());
                        continue;
                    }
                    // If an end marker appears before `<|message|>`, flush the plain text preceding it.
                    let first_end = find_marker(&self.buf, &G_ENDS);
                    let first_msg = self.buf.find(G_MSG);
                    if let Some((pe, ei)) = first_end {
                        if first_msg.is_none_or(|pm| pe < pm) {
                            let before = self.buf[..pe].to_string();
                            push_text(out, false, &before);
                            self.buf.drain(..pe + G_ENDS[ei].len());
                            continue;
                        }
                    }
                    // Tolerate a model that skips the header and writes text directly.
                    match first_msg {
                        Some(p) => {
                            if is_valid_glimmer_header(&self.buf[..p]) {
                                let header = self.buf[..p].replace(G_START, "");
                                let recipient = header
                                    .split_whitespace()
                                    .find_map(|w| w.strip_prefix("to="))
                                    .unwrap_or("user")
                                    .to_string();
                                self.buf.drain(..p + G_MSG.len());
                                self.state = GState::Body { reasoning: recipient == "self" };
                            } else if let Some(gs) = self.buf[..p].find(G_START) {
                                if gs > 0 {
                                    let before = self.buf[..gs].to_string();
                                    push_text(out, false, &before);
                                    self.buf.drain(..gs);
                                } else {
                                    self.buf.drain(..G_START.len());
                                    self.state = GState::Body { reasoning: false };
                                }
                            } else {
                                let before = self.buf[..p].to_string();
                                push_text(out, false, &before);
                                self.buf.drain(..p + G_MSG.len());
                                self.state = GState::Body { reasoning: false };
                            }
                        }
                        None => {
                            if eof || !is_glimmer_header_prefix(&self.buf) {
                                if self.buf.starts_with(G_START) {
                                    self.buf.drain(..G_START.len());
                                }
                                self.state = GState::Body { reasoning: false };
                                continue;
                            }
                            return;
                        }
                    }
                }
                GState::Body { reasoning } => {
                    let mut markers: Vec<&str> = G_ENDS.to_vec();
                    markers.push(G_CALLS_OPEN);
                    markers.push(G_START);
                    match find_marker(&self.buf, &markers) {
                        Some((p, i)) => {
                            let text = self.buf[..p].to_string();
                            push_text(out, reasoning, &text);
                            let m = markers[i];
                            self.buf.drain(..p + m.len());
                            self.state = if m == G_CALLS_OPEN {
                                GState::Calls
                            } else if m == G_START {
                                // New message starts; put the marker context back for the header.
                                GState::Header
                            } else {
                                GState::Header
                            };
                        }
                        None => {
                            let hold = if eof { 0 } else { held_suffix(&self.buf, &markers) };
                            let cut = self.buf.len() - hold;
                            let text = self.buf[..cut].to_string();
                            push_text(out, reasoning, &text);
                            self.buf.drain(..cut);
                            return;
                        }
                    }
                }
                GState::Calls => match self.buf.find(G_CALLS_CLOSE) {
                    Some(p) => {
                        let block = self.buf[..p].to_string();
                        self.parse_calls(&block, out);
                        self.buf.drain(..p + G_CALLS_CLOSE.len());
                        self.state = GState::Body { reasoning: false };
                    }
                    None if eof => {
                        let block = std::mem::take(&mut self.buf);
                        self.parse_calls(&block, out);
                        return;
                    }
                    None => return,
                },
            }
        }
    }
}

impl OutputParser for GlimmerParser {
    fn push(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        let mut out = vec![];
        self.run(&mut out, false);
        out
    }
    fn finish(&mut self) -> Vec<Delta> {
        let mut out = vec![];
        self.run(&mut out, true);
        out
    }
}

// ---------------------------------------------------------------- Inkling 1 / 2

/// Parser for the Inkling assistant turn (port of llama.cpp `common/parsers/inkling.cpp`): a
/// list of blocks, each closed by `<|end_message|>`, and the turn ends with
/// `<|content_model_end_sampling|>`:
///   `<|message_model|><|content_thinking|>…<|end_message|>`        -> reasoning
///   `<|message_model|><|content_text|>…<|end_message|>`            -> content
///   `<|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>` -> tool call
/// The generation prompt already ends with `<|message_model|>`, so the first block has no header.
#[derive(Default)]
pub struct InklingParser {
    buf: String,
    state: IState,
    calls: usize,
}

#[derive(Debug, Default, PartialEq)]
enum IState {
    /// Between blocks: expecting a header and/or a content-kind marker.
    #[default]
    Between,
    Think,
    Text,
    Tool,
    Done,
}

const I_HEADER: &str = "<|message_model|>";
const I_THINK: &str = "<|content_thinking|>";
const I_TEXT: &str = "<|content_text|>";
const I_TOOL: &str = "<|content_invoke_tool_json|>";
const I_END: &str = "<|end_message|>";
const I_END_TURN: &str = "<|content_model_end_sampling|>";
/// A tool name between header and `<|content_invoke_tool_json|>` is short; anything longer
/// without a marker is plain text the model wrote outside a block.
const I_MAX_PENDING: usize = 256;

impl InklingParser {
    fn tool_call(&mut self, out: &mut Vec<Delta>, body: &str) {
        let body = body.trim();
        let parsed: Option<Value> = serde_json::from_str(body).ok();
        let (name, args) = match parsed.as_ref().and_then(Value::as_object) {
            Some(o) => (
                o.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
                o.get("args").or_else(|| o.get("arguments")).cloned().unwrap_or(Value::Object(Map::new())),
            ),
            None => {
                push_text(out, false, body);
                return;
            }
        };
        let arguments = match args {
            Value::String(s) => s,
            v => v.to_string(),
        };
        out.push(Delta::ToolCall { index: self.calls, id: call_id(), name, arguments });
        self.calls += 1;
    }

    fn run(&mut self, out: &mut Vec<Delta>, last: bool) {
        loop {
            match self.state {
                IState::Done => {
                    self.buf.clear();
                    return;
                }
                IState::Between => {
                    let markers = [I_HEADER, I_THINK, I_TEXT, I_TOOL, I_END_TURN, I_END];
                    match find_marker(&self.buf, &markers) {
                        Some((pos, mi)) => {
                            let pending = self.buf[..pos].to_string();
                            self.buf.drain(..pos + markers[mi].len());
                            match markers[mi] {
                                I_THINK => self.state = IState::Think,
                                I_TEXT => self.state = IState::Text,
                                I_TOOL => self.state = IState::Tool,
                                I_END_TURN => self.state = IState::Done,
                                _ => {}
                            }
                            // Text before a tool marker is the tool's name (it is also in the JSON).
                            if markers[mi] != I_TOOL {
                                push_text(out, false, &pending);
                            }
                        }
                        None => {
                            if last || self.buf.len() > I_MAX_PENDING {
                                let t = std::mem::take(&mut self.buf);
                                push_text(out, false, &t);
                            }
                            return;
                        }
                    }
                }
                IState::Think | IState::Text => {
                    let reasoning = self.state == IState::Think;
                    // A block is closed by `<|end_message|>`; tolerate a missing close.
                    let ends = [I_END, I_HEADER, I_END_TURN];
                    match find_marker(&self.buf, &ends) {
                        Some((pos, mi)) => {
                            let t = self.buf[..pos].to_string();
                            push_text(out, reasoning, &t);
                            let consume = if ends[mi] == I_END { pos + I_END.len() } else { pos };
                            self.buf.drain(..consume);
                            self.state = IState::Between;
                        }
                        None => {
                            let hold = if last { 0 } else { held_suffix(&self.buf, &ends) };
                            let cut = self.buf.len() - hold;
                            let t: String = self.buf.drain(..cut).collect();
                            push_text(out, reasoning, &t);
                            return;
                        }
                    }
                }
                IState::Tool => match self.buf.find(I_END) {
                    Some(pos) => {
                        let body = self.buf[..pos].to_string();
                        self.buf.drain(..pos + I_END.len());
                        self.tool_call(out, &body);
                        self.state = IState::Between;
                    }
                    None => {
                        if last {
                            let body = std::mem::take(&mut self.buf);
                            let body = body.split(I_END_TURN).next().unwrap_or_default().to_string();
                            self.tool_call(out, &body);
                            self.state = IState::Done;
                        }
                        return;
                    }
                },
            }
        }
    }
}

impl OutputParser for InklingParser {
    fn push(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        let mut out = vec![];
        self.run(&mut out, false);
        out
    }
    fn finish(&mut self) -> Vec<Delta> {
        let mut out = vec![];
        self.run(&mut out, true);
        out
    }
}

// ---------------------------------------------------------------- Gemma

/// Parser for Gemma's native tool-call DSL (from its chat template):
///   `<|tool_call>call:NAME{key:<|"|>value<|"|>,k2:123}<tool_call|>`
/// where `<|"|>` wraps string keys/values. Converts a call to an OpenAI `tool_calls`
/// entry; plain text becomes content, and the model's thought channel becomes reasoning.
pub struct GemmaParser {
    buf: String,
    calls: usize,
    tools: Option<Value>,
    reasoning: bool,
}

const GM_START: &str = "<|tool_call>";
const GM_END: &str = "<tool_call|>";
const GM_QUOTE: &str = "<|\"|>";
const GM_THOUGHT: &str = "<|channel>thought";
const GM_CHAN_END: &str = "<channel|>";
const GM_CHAN: &str = "<|channel>";
// Scaffolding tokens that may leak into generation but are never user-visible content.
const GM_DROP: [&str; 7] =
    ["<|tool_response>", "<tool_response|>", "<|tool>", "<|turn>", "<|think|>", "<|image|>", "<|audio|>"];

impl GemmaParser {
    pub fn new(tools: Option<Value>) -> Self {
        Self { buf: String::new(), calls: 0, tools, reasoning: false }
    }

    fn param_is_string(&self, func: &str, param: &str) -> bool {
        let Some(tools) = self.tools.as_ref().and_then(Value::as_array) else { return false };
        tools.iter().any(|t| {
            let f = t.get("function").unwrap_or(t);
            f.get("name").and_then(Value::as_str) == Some(func)
                && f.pointer(&format!("/parameters/properties/{param}/type")).and_then(Value::as_str) == Some("string")
        })
    }

    /// Emit a run of non-tool-call text as content/reasoning, dropping scaffolding tokens
    /// and routing the thought channel to reasoning.
    fn emit_text(&mut self, mut s: String, out: &mut Vec<Delta>) {
        // Thought channel: `<|channel>thought ... <channel|>` → reasoning.
        while let Some(p) = s.find(GM_THOUGHT) {
            let before = s[..p].to_string();
            if !before.is_empty() {
                push_text(out, self.reasoning, &self.clean(&before));
            }
            match s[p..].find(GM_CHAN_END) {
                Some(e) => {
                    let thought = &s[p + GM_THOUGHT.len()..p + e];
                    push_text(out, true, &self.clean(thought));
                    s = s[p + e + GM_CHAN_END.len()..].to_string();
                }
                None => {
                    // open thought: rest is reasoning
                    let thought = s[p + GM_THOUGHT.len()..].to_string();
                    push_text(out, true, &self.clean(&thought));
                    return;
                }
            }
        }
        let c = self.clean(&s);
        if !c.is_empty() {
            push_text(out, self.reasoning, &c);
        }
    }

    /// Strip scaffolding/channel tokens from a text run.
    fn clean(&self, s: &str) -> String {
        let mut t = s.to_string();
        for m in GM_DROP.iter().chain([GM_CHAN, GM_CHAN_END, GM_QUOTE].iter()) {
            if t.contains(m) {
                t = t.replace(m, "");
            }
        }
        t
    }

    fn parse_call(&mut self, body: &str, out: &mut Vec<Delta>) {
        // body = `call:NAME{ARGS}` (possibly with surrounding whitespace).
        let body = body.trim();
        let after = body.strip_prefix("call:").unwrap_or(body);
        let (name, argstr) = match after.find('{') {
            Some(b) => {
                let name = after[..b].trim().to_string();
                let close = after.rfind('}').unwrap_or(after.len());
                (name, after.get(b + 1..close).unwrap_or("").to_string())
            }
            None => (after.trim().to_string(), String::new()),
        };
        let mut args = Map::new();
        for pair in split_top(&argstr, ',') {
            if pair.trim().is_empty() {
                continue;
            }
            let kv = split_top(&pair, ':');
            if kv.len() < 2 {
                continue;
            }
            let key = strip_quotes(kv[0].trim());
            let raw = kv[1..].join(":");
            args.insert(key.clone(), self.value(&name, &key, raw.trim()));
        }
        out.push(Delta::ToolCall {
            index: self.calls,
            id: call_id(),
            name,
            arguments: Value::Object(args).to_string(),
        });
        self.calls += 1;
    }

    fn value(&self, func: &str, key: &str, v: &str) -> Value {
        if v.starts_with(GM_QUOTE) {
            Value::String(strip_quotes(v))
        } else if v.starts_with('{') {
            let inner = &v[1..v.rfind('}').unwrap_or(v.len())];
            let mut m = Map::new();
            for pair in split_top(inner, ',') {
                let kv = split_top(&pair, ':');
                if kv.len() >= 2 {
                    let k = strip_quotes(kv[0].trim());
                    m.insert(k.clone(), self.value(func, &k, kv[1..].join(":").trim()));
                }
            }
            Value::Object(m)
        } else if self.param_is_string(func, key) {
            Value::String(v.to_string())
        } else {
            serde_json::from_str::<Value>(v).unwrap_or_else(|_| Value::String(v.to_string()))
        }
    }

    fn run(&mut self, out: &mut Vec<Delta>, eof: bool) {
        loop {
            match self.buf.find(GM_START) {
                Some(p) => {
                    let before = self.buf[..p].to_string();
                    self.emit_text(before, out);
                    match self.buf[p..].find(GM_END) {
                        Some(e) => {
                            let body = self.buf[p + GM_START.len()..p + e].to_string();
                            self.parse_call(&body, out);
                            self.buf.drain(..p + e + GM_END.len());
                        }
                        None => {
                            // Incomplete call: hold it until the end marker arrives.
                            self.buf.drain(..p);
                            if eof {
                                self.buf.clear();
                            }
                            break;
                        }
                    }
                }
                None => {
                    // No start marker: emit all but a possible partial start suffix.
                    let hold = if eof { 0 } else { held_suffix(&self.buf, &[GM_START, GM_THOUGHT, GM_CHAN]) };
                    let upto = self.buf.len() - hold;
                    if self.buf.is_char_boundary(upto) {
                        let text = self.buf[..upto].to_string();
                        self.emit_text(text, out);
                        self.buf.drain(..upto);
                    }
                    break;
                }
            }
        }
    }
}

impl OutputParser for GemmaParser {
    fn push(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        let mut out = vec![];
        self.run(&mut out, false);
        out
    }
    fn finish(&mut self) -> Vec<Delta> {
        let mut out = vec![];
        self.run(&mut out, true);
        out
    }
}

/// Split `s` on top-level `delim` — not inside a `<|"|>…<|"|>` quote or `{}`/`[]` nesting.
fn split_top(s: &str, delim: char) -> Vec<String> {
    let mut parts = vec![];
    let mut depth = 0i32;
    let mut inq = false;
    let mut start = 0;
    let mut i = 0;
    while i < s.len() {
        if s[i..].starts_with(GM_QUOTE) {
            inq = !inq;
            i += GM_QUOTE.len();
            continue;
        }
        let c = s[i..].chars().next().unwrap();
        if !inq {
            match c {
                '{' | '[' => depth += 1,
                '}' | ']' => depth -= 1,
                _ if c == delim && depth == 0 => {
                    parts.push(s[start..i].to_string());
                    i += c.len_utf8();
                    start = i;
                    continue;
                }
                _ => {}
            }
        }
        i += c.len_utf8();
    }
    parts.push(s[start..].to_string());
    parts
}

/// Remove `<|"|>` wrappers (and surrounding whitespace) from a key/value.
fn strip_quotes(s: &str) -> String {
    let t = s.trim();
    t.strip_prefix(GM_QUOTE).and_then(|t| t.strip_suffix(GM_QUOTE)).unwrap_or(t).replace(GM_QUOTE, "")
}

// ---------------------------------------------------------------- Hermes / Qwen / Llama / Universal
//
// Handles:
// - `<think>…</think>` AND `[THINK]…[/THINK]` reasoning blocks
// - `<tool_call>{"name": "fn", "arguments": {...}}</tool_call>` (Qwen 2.5/3, Hermes, Solar, Yi)
// - `[TOOL_CALLS]name[ARGS]{...}` (Mistral v0.3 / Nemo / Ministral)
// - `<|python_tag|>{"name": "fn", "parameters": {...}}` (Llama 3.1/3.2/3.3/4)

#[derive(Default)]
pub struct HermesQwenParser {
    tools: Option<Value>,
    buf: String,
    in_think: Option<&'static str>, // closing tag `</think>` or `[/THINK]`
    in_mistral_tool: bool,
    mistral_name: String,
    calls: usize,
}

const HQ_THINK: &str = "<think>";
const HQ_END_THINK: &str = "</think>";
const HQ_CALL_OPEN: &str = "<tool_call>";
const HQ_CALL_CLOSE: &str = "</tool_call>";
const HQ_PYTAG: &str = "<|python_tag|>";

impl HermesQwenParser {
    pub fn new(tools: Option<Value>, think_open: bool) -> Self {
        Self { tools, in_think: think_open.then_some(HQ_END_THINK), ..Self::default() }
    }

    /// JSON schema `type` of parameter `param` of function `func` from the request's `tools`.
    fn param_type(&self, func: &str, param: &str) -> Option<String> {
        let tools = self.tools.as_ref()?.as_array()?;
        for t in tools {
            let f = t.get("function").unwrap_or(t);
            if f.get("name").and_then(Value::as_str) == Some(func) {
                let ty = f.get("parameters")?.get("properties")?.get(param)?.get("type")?;
                return Some(match ty {
                    Value::String(s) => s.clone(),
                    Value::Array(a) => a.iter().filter_map(Value::as_str).find(|s| *s != "null")?.to_string(),
                    _ => return None,
                });
            }
        }
        None
    }

    /// Qwen3-Coder / Nemotron-H XML call: `<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>`.
    fn emit_xml_tool(&mut self, raw: &str, out: &mut Vec<Delta>) -> bool {
        let Some(fpos) = raw.find("<function=") else { return false };
        let rest = &raw[fpos + "<function=".len()..];
        let Some(gt) = rest.find('>') else { return false };
        let name = rest[..gt].trim().to_string();
        if name.is_empty() {
            return false;
        }
        let mut body = &rest[gt + 1..];
        let mut args = Map::new();
        while let Some(pp) = body.find("<parameter=") {
            let after = &body[pp + "<parameter=".len()..];
            let Some(pgt) = after.find('>') else { break };
            let key = after[..pgt].trim().to_string();
            let val_src = &after[pgt + 1..];
            let (val, next) = match val_src.find("</parameter>") {
                Some(e) => (&val_src[..e], &val_src[e + "</parameter>".len()..]),
                None => (val_src.trim_end_matches("</function>"), ""),
            };
            let val = val.strip_prefix('\n').unwrap_or(val);
            let val = val.strip_suffix('\n').unwrap_or(val);
            let json_val = match self.param_type(&name, &key).as_deref() {
                Some("string") => Value::String(val.to_string()),
                Some(_) => serde_json::from_str::<Value>(val.trim()).unwrap_or_else(|_| Value::String(val.to_string())),
                None => {
                    let t = val.trim();
                    match serde_json::from_str::<Value>(t) {
                        Ok(v @ (Value::Object(_) | Value::Array(_) | Value::Bool(_) | Value::Number(_))) => v,
                        _ => Value::String(val.to_string()),
                    }
                }
            };
            args.insert(key, json_val);
            body = next;
        }
        out.push(Delta::ToolCall {
            index: self.calls,
            id: call_id(),
            name,
            arguments: Value::Object(args).to_string(),
        });
        self.calls += 1;
        true
    }

    fn emit_tool(&mut self, raw: &str, out: &mut Vec<Delta>) -> bool {
        self.emit_json_tool(raw, out) || self.emit_xml_tool(raw, out)
    }

    fn emit_json_tool(&mut self, raw: &str, out: &mut Vec<Delta>) -> bool {
        let trimmed = raw.trim();
        let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
            return false;
        };
        let Some(name) = v.get("name").and_then(Value::as_str) else {
            return false;
        };
        let args_val =
            v.get("arguments").or_else(|| v.get("parameters")).cloned().unwrap_or_else(|| Value::Object(Map::new()));
        let arguments = match args_val {
            Value::String(s) => s,
            other => other.to_string(),
        };
        out.push(Delta::ToolCall { index: self.calls, id: call_id(), name: name.to_string(), arguments });
        self.calls += 1;
        true
    }

    fn run(&mut self, out: &mut Vec<Delta>, eof: bool) {
        loop {
            if let Some(close_tag) = self.in_think {
                if let Some(p) = self.buf.find(close_tag) {
                    let thought = self.buf[..p].to_string();
                    push_text(out, true, &thought);
                    self.buf.drain(..p + close_tag.len());
                    self.in_think = None;
                    continue;
                }
                let hold = if eof { 0 } else { held_suffix(&self.buf, &[close_tag]) };
                let cut = self.buf.len() - hold;
                if self.buf.is_char_boundary(cut) {
                    let thought = self.buf[..cut].to_string();
                    push_text(out, true, &thought);
                    self.buf.drain(..cut);
                }
                return;
            }

            if self.in_mistral_tool {
                if self.mistral_name.is_empty() {
                    if let Some(p) = self.buf.find(M_ARGS) {
                        self.mistral_name = self.buf[..p].trim().to_string();
                        self.buf.drain(..p + M_ARGS.len());
                    } else {
                        if eof {
                            let rem = std::mem::take(&mut self.buf);
                            push_text(out, false, &rem);
                            self.in_mistral_tool = false;
                        }
                        return;
                    }
                }
                let trimmed = self.buf.trim_start();
                let lead = self.buf.len() - trimmed.len();
                let mut it = serde_json::Deserializer::from_str(trimmed).into_iter::<Value>();
                match it.next() {
                    Some(Ok(v)) => {
                        let end = lead + it.byte_offset();
                        out.push(Delta::ToolCall {
                            index: self.calls,
                            id: call_id(),
                            name: std::mem::take(&mut self.mistral_name),
                            arguments: v.to_string(),
                        });
                        self.calls += 1;
                        self.buf.drain(..end);
                        self.in_mistral_tool = false;
                        continue;
                    }
                    _ => {
                        if eof {
                            self.in_mistral_tool = false;
                            self.buf.clear();
                        }
                        return;
                    }
                }
            }

            let markers = &[HQ_THINK, M_THINK, HQ_CALL_OPEN, M_CALLS, HQ_PYTAG, M_EOS];
            match find_marker(&self.buf, markers) {
                Some((p, idx)) => {
                    let before = self.buf[..p].to_string();
                    push_text(out, false, &before);
                    let m = markers[idx];
                    match m {
                        HQ_THINK => {
                            self.buf.drain(..p + m.len());
                            self.in_think = Some(HQ_END_THINK);
                        }
                        M_THINK => {
                            self.buf.drain(..p + m.len());
                            self.in_think = Some(M_ENDTHINK);
                        }
                        M_CALLS => {
                            self.buf.drain(..p + m.len());
                            self.in_mistral_tool = true;
                        }
                        HQ_CALL_OPEN => {
                            let body_start = p + m.len();
                            if let Some(rel_end) = self.buf[body_start..].find(HQ_CALL_CLOSE) {
                                let body = self.buf[body_start..body_start + rel_end].to_string();
                                let _ = self.emit_tool(&body, out);
                                self.buf.drain(..body_start + rel_end + HQ_CALL_CLOSE.len());
                            } else {
                                self.buf.drain(..p);
                                if eof {
                                    let body = self.buf[m.len()..].to_string();
                                    let _ = self.emit_tool(&body, out);
                                    self.buf.clear();
                                }
                                return;
                            }
                        }
                        HQ_PYTAG => {
                            let body_start = p + m.len();
                            let trimmed = self.buf[body_start..].trim_start();
                            let lead = self.buf[body_start..].len() - trimmed.len();
                            let mut it = serde_json::Deserializer::from_str(trimmed).into_iter::<Value>();
                            if let Some(Ok(v)) = it.next() {
                                let end = body_start + lead + it.byte_offset();
                                let s = v.to_string();
                                let _ = self.emit_json_tool(&s, out);
                                self.buf.drain(..end);
                            } else {
                                self.buf.drain(..p);
                                if eof {
                                    self.buf.clear();
                                }
                                return;
                            }
                        }
                        _ => {
                            self.buf.drain(..p + m.len());
                        }
                    }
                }
                None => {
                    let hold = if eof { 0 } else { held_suffix(&self.buf, markers) };
                    let cut = self.buf.len() - hold;
                    if self.buf.is_char_boundary(cut) {
                        let text = self.buf[..cut].to_string();
                        push_text(out, false, &text);
                        self.buf.drain(..cut);
                    }
                    return;
                }
            }
        }
    }
}

impl OutputParser for HermesQwenParser {
    fn push(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        let mut out = vec![];
        self.run(&mut out, false);
        out
    }
    fn finish(&mut self) -> Vec<Delta> {
        let mut out = vec![];
        self.run(&mut out, true);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling_blocks_split_into_reasoning_content_and_tools() {
        let s = "<|content_thinking|>The user said hello.<|end_message|><|message_model|><|content_text|>Hi **there**!<|end_message|><|content_model_end_sampling|>";
        for chunk in [1, 3, 7, 64] {
            let (c, r, t) = collapse(feed(&mut InklingParser::default(), s, chunk));
            assert_eq!(r, "The user said hello.", "chunk {chunk}");
            assert_eq!(c, "Hi **there**!", "chunk {chunk}");
            assert!(t.is_empty());
        }
        // Header echoed at the start (as in the TUI screenshot) is consumed too.
        let s2 = "<|message_model|><|content_thinking|>think<|end_message|><|message_model|><|content_text|>ok<|end_message|>";
        let (c, r, _) = collapse(feed(&mut InklingParser::default(), s2, 5));
        assert_eq!((c.as_str(), r.as_str()), ("ok", "think"));
        let s3 = "<|content_thinking|>need weather<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}<|end_message|><|content_model_end_sampling|>";
        let (c, r, t) = collapse(feed(&mut InklingParser::default(), s3, 4));
        assert_eq!(r, "need weather");
        assert!(c.is_empty(), "{c:?}");
        assert_eq!(t, vec![("get_weather".to_string(), json!({"city": "Oslo"}))]);
    }
    use serde_json::json;

    fn feed(p: &mut dyn OutputParser, s: &str, chunk: usize) -> Vec<Delta> {
        let chars: Vec<char> = s.chars().collect();
        let mut out = vec![];
        for c in chars.chunks(chunk) {
            out.extend(p.push(&c.iter().collect::<String>()));
        }
        out.extend(p.finish());
        out
    }

    fn collapse(d: Vec<Delta>) -> (String, String, Vec<(String, Value)>) {
        let (mut c, mut r, mut t) = (String::new(), String::new(), vec![]);
        for x in d {
            match x {
                Delta::Content(s) => c += &s,
                Delta::Reasoning(s) => r += &s,
                Delta::ToolCall { name, arguments, .. } => t.push((name, serde_json::from_str(&arguments).unwrap())),
            }
        }
        (c, r, t)
    }

    #[test]
    fn gemma_tool_call_any_chunking() {
        let tools = json!([{"type":"function","function":{"name":"get_weather",
            "parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]);
        let s = "Sure.<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:3}<tool_call|>";
        for chunk in [1, 2, 3, 5, 100] {
            let mut p = GemmaParser::new(Some(tools.clone()));
            let (content, _r, calls) = collapse(feed(&mut p, s, chunk));
            assert_eq!(content, "Sure.", "chunk={chunk}");
            assert_eq!(calls.len(), 1, "chunk={chunk}");
            assert_eq!(calls[0].0, "get_weather");
            assert_eq!(calls[0].1, json!({"city": "Paris", "days": 3}), "chunk={chunk}");
        }
    }

    #[test]
    fn mistral_think_and_tools_any_chunking() {
        let s = "[THINK]need weather[/THINK]Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]get_time[ARGS]{}</s>";
        for chunk in [1, 2, 3, 7, 100] {
            let (c, r, t) = collapse(feed(&mut MistralParser::default(), s, chunk));
            assert_eq!(r, "need weather", "chunk {chunk}");
            assert_eq!(c, "Checking.");
            assert_eq!(t, vec![("get_weather".into(), json!({"city": "Paris"})), ("get_time".into(), json!({}))]);
        }
    }

    #[test]
    fn mistral_plain_text_with_brackets() {
        let (c, _, t) = collapse(feed(&mut MistralParser::default(), "array[0] and [TOOL] text", 2));
        assert_eq!(c, "array[0] and [TOOL] text");
        assert!(t.is_empty());
    }

    #[test]
    fn glimmer_channels_and_calls() {
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]);
        let s = " to=self<|message|>user wants weather<|eom|><|start|>assistant to=commentary<|message|>Looking it up.<|eom|><|start|>assistant to=functions.get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"functions.get_weather\">\n<atem:parameter name=\"city\">007</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>";
        for chunk in [1, 5, 1000] {
            let (c, r, t) = collapse(feed(&mut GlimmerParser::new(Some(tools.clone())), s, chunk));
            assert_eq!(r, "user wants weather");
            assert_eq!(c.trim(), "Looking it up.");
            assert_eq!(t, vec![("get_weather".into(), json!({"city": "007", "days": 3}))], "chunk {chunk}");
        }
    }

    #[test]
    fn glimmer_final_answer() {
        let (c, r, _) = collapse(feed(&mut GlimmerParser::new(None), " to=user<|message|>Hello there.<|eot|>", 3));
        assert_eq!(c, "Hello there.");
        assert!(r.is_empty());
    }

    #[test]
    fn glimmer_ignore_eos_unexpected_eot_streams_without_swallowing() {
        let tail = "Continuation text without a Glimmer header that exceeds 260 characters: ".repeat(5);
        let s =
            format!(" to=user<|message|>First answer.<|eot|><|eot|>{tail}<|start|>assistant to=user<|message|>Second.");
        for chunk in [1, 3, 17, 1000] {
            let mut p = GlimmerParser::new(None);
            // Verify streaming emits chunks well before 256 chars after `<|eot|>`!
            let mut streamed_before_finish = String::new();
            let chars: Vec<char> = s.chars().collect();
            for c in chars.chunks(chunk) {
                for d in p.push(&c.iter().collect::<String>()) {
                    if let Delta::Content(txt) = d {
                        streamed_before_finish.push_str(&txt);
                    }
                }
            }
            assert!(streamed_before_finish.contains("Continuation text"), "chunk={chunk}");
            for d in p.finish() {
                if let Delta::Content(txt) = d {
                    streamed_before_finish.push_str(&txt);
                }
            }
            assert_eq!(streamed_before_finish, format!("First answer.{tail}Second."), "chunk={chunk}");
        }
    }

    #[test]
    fn hermes_qwen_think_and_tool_calls_any_chunking() {
        let s = "<think>Check weather first.</think>Let me check.<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}</tool_call>";
        for chunk in [1, 2, 5, 19, 200] {
            let mut p = HermesQwenParser::default();
            let (c, r, t) = collapse(feed(&mut p, s, chunk));
            assert_eq!(r, "Check weather first.", "chunk={chunk}");
            assert_eq!(c, "Let me check.", "chunk={chunk}");
            assert_eq!(t, vec![("get_weather".into(), json!({"city": "Tokyo"}))], "chunk={chunk}");
        }
    }

    #[test]
    fn ripple_layout_think_and_tool_call_any_chunking() {
        // `<think>\n{reasoning}\n</think>\n\n<tool_call>\n{json}\n</tool_call>` (Ripple chat_template.jinja).
        let s = "<think>\nNeed the weather.\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>";
        for chunk in [1, 3, 7, 200] {
            let mut p = parser_for(&crate::arch::Arch::Ripple, None);
            let (c, r, t) = collapse(feed(p.as_mut(), s, chunk));
            assert_eq!(r.trim(), "Need the weather.", "chunk={chunk}");
            assert!(c.trim().is_empty(), "content {c:?} chunk={chunk}");
            assert_eq!(t, vec![("get_weather".into(), json!({"city": "Oslo"}))], "chunk={chunk}");
        }
    }

    #[test]
    fn nemotron_h_open_think_and_xml_tool_call_any_chunking() {
        // Generation prompt ends with `<think>`; reasoning closes with a bare `</think>`; calls use the
        // Qwen3-Coder XML layout from the Nemotron-H chat template.
        let tools = json!([{"type":"function","function":{"name":"get_weather",
            "parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]);
        let s = "Need the weather.\n</think>\n\nChecking.\n<tool_call>\n<function=get_weather>\n<parameter=city>\n007\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        for chunk in [1, 3, 7, 200] {
            let mut p = parser_for_prompt(&crate::arch::Arch::NemotronH, Some(&tools), true);
            let (c, r, t) = collapse(feed(p.as_mut(), s, chunk));
            assert_eq!(r.trim(), "Need the weather.", "chunk={chunk}");
            assert_eq!(c.trim(), "Checking.", "chunk={chunk}");
            assert_eq!(t, vec![("get_weather".into(), json!({"city": "007", "days": 3}))], "chunk={chunk}");
        }
        assert!(prompt_opens_think("<|im_start|>assistant\n<think>"));
        assert!(prompt_opens_think("<|im_start|>assistant\n<think>\n"));
        assert!(!prompt_opens_think("<|im_start|>assistant\n<think></think>"));
    }
}
