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
    match arch {
        crate::arch::Arch::MuseGlimmer => Box::new(GlimmerParser::new(tools.cloned())),
        _ => Box::new(MistralParser::default()),
    }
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
                    // Tolerate a model that skips the header and writes text directly.
                    match self.buf.find(G_MSG) {
                        Some(p) => {
                            let header = self.buf[..p].replace(G_START, "");
                            let recipient = header
                                .split_whitespace()
                                .find_map(|w| w.strip_prefix("to="))
                                .unwrap_or("user")
                                .to_string();
                            self.buf.drain(..p + G_MSG.len());
                            self.state = GState::Body { reasoning: recipient == "self" };
                        }
                        None => {
                            if eof
                                || (self.buf.len() > 256
                                    && !self.buf.contains(G_START)
                                    && !self.buf.trim_start().starts_with("assistant")
                                    && !self.buf.trim_start().starts_with("to="))
                            {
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

#[cfg(test)]
mod tests {
    use super::*;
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
}
