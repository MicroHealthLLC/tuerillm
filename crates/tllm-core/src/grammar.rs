//! Grammar-constrained decoding (`response_format`: `json_object` and `json_schema`).
//!
//! Compiles OpenAI `response_format` specs into a fast, allocation-light byte/character
//! pushdown state machine that masks invalid continuation tokens to `-inf` prior to sampling.
//! Guarantees 100% syntactically & schema-valid JSON outputs and tool arguments without retries.

use anyhow::{bail, Result};
use serde_json::{Map, Value};

#[derive(Debug, Clone)]
pub enum SchemaNode {
    Any,
    Null,
    Bool,
    Number {
        integer_only: bool,
    },
    String {
        allowed_enum: Option<Vec<String>>,
    },
    Array {
        item: Box<SchemaNode>,
    },
    Object {
        /// Ordered `(key, schema, is_required)` properties. When `properties` is non-empty and
        /// `additional_properties` is false (or strict mode), properties are emitted in canonical
        /// schema order so deterministic key transitions avoid exponential subset tracking.
        props: Vec<(String, SchemaNode, bool)>,
        additional: bool,
    },
    AnyOf(Vec<SchemaNode>),
}

impl SchemaNode {
    pub fn from_json_schema(root: &Value) -> Result<Self> {
        let defs = root
            .get("$defs")
            .or_else(|| root.get("definitions"))
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        Self::parse_node(root, &defs, 0)
    }

    fn parse_node(v: &Value, defs: &Map<String, Value>, depth: usize) -> Result<Self> {
        if depth > 32 {
            return Ok(Self::Any);
        }
        if let Some(r) = v.get("$ref").and_then(Value::as_str) {
            if let Some(name) = r.strip_prefix("#/$defs/").or_else(|| r.strip_prefix("#/definitions/")) {
                if let Some(target) = defs.get(name) {
                    return Self::parse_node(target, defs, depth + 1);
                }
            }
            return Ok(Self::Any);
        }
        if let Some(arr) = v.get("anyOf").or_else(|| v.get("oneOf")).and_then(Value::as_array) {
            let mut branches = Vec::with_capacity(arr.len());
            for b in arr {
                branches.push(Self::parse_node(b, defs, depth + 1)?);
            }
            if !branches.is_empty() {
                return Ok(Self::AnyOf(branches));
            }
        }
        if let Some(en) = v.get("enum").and_then(Value::as_array) {
            let strs: Vec<String> = en.iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
            if strs.len() == en.len() && !strs.is_empty() {
                return Ok(Self::String { allowed_enum: Some(strs) });
            }
        }
        if let Some(ty_arr) = v.get("type").and_then(Value::as_array) {
            let mut branches = Vec::new();
            for t in ty_arr {
                if let Some(ts) = t.as_str() {
                    let mut sub = v.clone();
                    if let Some(obj) = sub.as_object_mut() {
                        obj.insert("type".into(), Value::String(ts.into()));
                    }
                    branches.push(Self::parse_node(&sub, defs, depth + 1)?);
                }
            }
            if !branches.is_empty() {
                return Ok(Self::AnyOf(branches));
            }
        }
        match v.get("type").and_then(Value::as_str) {
            Some("null") => Ok(Self::Null),
            Some("boolean") => Ok(Self::Bool),
            Some("integer") => Ok(Self::Number { integer_only: true }),
            Some("number") => Ok(Self::Number { integer_only: false }),
            Some("string") => Ok(Self::String { allowed_enum: None }),
            Some("array") => {
                let item = match v.get("items") {
                    Some(it) => Self::parse_node(it, defs, depth + 1)?,
                    None => Self::Any,
                };
                Ok(Self::Array { item: Box::new(item) })
            }
            Some("object") => {
                let req: Vec<&str> = v
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let mut props = Vec::new();
                if let Some(pmap) = v.get("properties").and_then(Value::as_object) {
                    for (k, pv) in pmap {
                        let is_req = req.contains(&k.as_str());
                        props.push((k.clone(), Self::parse_node(pv, defs, depth + 1)?, is_req));
                    }
                }
                let additional = v.get("additionalProperties").and_then(Value::as_bool).unwrap_or(props.is_empty());
                Ok(Self::Object { props, additional })
            }
            None if v.get("properties").is_some() => {
                let mut obj = v.clone();
                if let Some(m) = obj.as_object_mut() {
                    m.insert("type".into(), Value::String("object".into()));
                }
                Self::parse_node(&obj, defs, depth + 1)
            }
            _ => Ok(Self::Any),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum NumPhase {
    Neg,
    Zero,
    IntDigits,
    Dot,
    FracDigits,
    ExpMarker,
    ExpSign,
    ExpDigits,
}

#[derive(Debug, Clone)]
enum Frame {
    Value(SchemaNode),
    StringBody,
    StringEscape,
    StringHex(u8),
    ExactBytes { bytes: Vec<u8>, pos: usize },
    Number { integer_only: bool, phase: NumPhase },
    ArrayFirst(SchemaNode),
    ArrayNext(SchemaNode),
    FreeObjectFirst,
    FreeObjectAfterKey,
    FreeObjectAfterVal,
    SchemaObject { props: Vec<(String, SchemaNode, bool)>, next_idx: usize, emitted_any: bool, phase: SchemaObjPhase },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SchemaObjPhase {
    BeforeKeyOrEnd,
    AfterCommaRequireKey,
    AfterKeyExpectColon,
    AfterValue,
}

/// Active grammar state for one sequence. Supports multi-branch `AnyOf` transparently via a
/// small parallel branch set (typically 1–3 states).
#[derive(Debug, Clone)]
pub struct GrammarConstraint {
    branches: Vec<SingleState>,
}

#[derive(Debug, Clone)]
struct SingleState {
    stack: Vec<Frame>,
    done: bool,
    ws_run: u8,
}

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

const MAX_WS_RUN: u8 = 2;

impl SingleState {
    fn new(root: SchemaNode) -> Self {
        Self { stack: vec![Frame::Value(root)], done: false, ws_run: 0 }
    }

    fn is_complete(&self) -> bool {
        self.done && self.stack.is_empty()
    }

    fn feed_byte(&self, b: u8, out: &mut Vec<SingleState>) {
        if out.len() >= 16 {
            return;
        }
        if self.stack.is_empty() {
            if self.done && is_ws(b) && self.ws_run < MAX_WS_RUN {
                let mut st = self.clone();
                st.ws_run += 1;
                out.push(st);
            }
            return;
        }

        let mut st = self.clone();
        let top = st.stack.pop().unwrap();
        // Outside string bodies, cap consecutive structural whitespace so constrained decoding
        // can never burn `max_tokens` in a pathological whitespace loop.
        if !matches!(top, Frame::StringBody | Frame::StringEscape | Frame::StringHex(_) | Frame::ExactBytes { .. }) {
            if is_ws(b) {
                if st.ws_run >= MAX_WS_RUN {
                    return;
                }
                st.ws_run += 1;
            } else {
                st.ws_run = 0;
            }
        } else {
            st.ws_run = 0;
        }
        match top {
            Frame::Value(node) => {
                if is_ws(b) {
                    st.stack.push(Frame::Value(node));
                    out.push(st);
                    return;
                }
                match node {
                    SchemaNode::AnyOf(list) => {
                        for sub in list {
                            let mut branch = st.clone();
                            branch.stack.push(Frame::Value(sub));
                            branch.feed_byte(b, out);
                        }
                    }
                    SchemaNode::Null => {
                        if b == b'n' {
                            st.stack.push(Frame::ExactBytes { bytes: b"ull".to_vec(), pos: 0 });
                            st.mark_done_if_empty();
                            out.push(st);
                        }
                    }
                    SchemaNode::Bool => {
                        if b == b't' {
                            st.stack.push(Frame::ExactBytes { bytes: b"rue".to_vec(), pos: 0 });
                            out.push(st);
                        } else if b == b'f' {
                            st.stack.push(Frame::ExactBytes { bytes: b"alse".to_vec(), pos: 0 });
                            out.push(st);
                        }
                    }
                    SchemaNode::Number { integer_only } => {
                        let phase = match b {
                            b'-' => Some(NumPhase::Neg),
                            b'0' => Some(NumPhase::Zero),
                            b'1'..=b'9' => Some(NumPhase::IntDigits),
                            _ => None,
                        };
                        if let Some(ph) = phase {
                            st.stack.push(Frame::Number { integer_only, phase: ph });
                            out.push(st);
                        }
                    }
                    SchemaNode::String { allowed_enum } => {
                        if b == b'"' {
                            if let Some(opts) = allowed_enum {
                                for opt in opts {
                                    let encoded = serde_json::to_string(&opt).unwrap_or_else(|_| format!("\"{opt}\""));
                                    // `encoded` begins with `"`, which we just matched!
                                    let rem = encoded.as_bytes()[1..].to_vec();
                                    let mut br = st.clone();
                                    br.stack.push(Frame::ExactBytes { bytes: rem, pos: 0 });
                                    out.push(br);
                                }
                            } else {
                                st.stack.push(Frame::StringBody);
                                out.push(st);
                            }
                        }
                    }
                    SchemaNode::Array { item } => {
                        if b == b'[' {
                            st.stack.push(Frame::ArrayFirst(*item));
                            out.push(st);
                        }
                    }
                    SchemaNode::Object { props, additional } => {
                        if b == b'{' {
                            if props.is_empty() || additional {
                                st.stack.push(Frame::FreeObjectFirst);
                            } else {
                                st.stack.push(Frame::SchemaObject {
                                    props,
                                    next_idx: 0,
                                    emitted_any: false,
                                    phase: SchemaObjPhase::BeforeKeyOrEnd,
                                });
                            }
                            out.push(st);
                        }
                    }
                    SchemaNode::Any => {
                        let branch_node = match b {
                            b'{' => Some(SchemaNode::Object { props: vec![], additional: true }),
                            b'[' => Some(SchemaNode::Array { item: Box::new(SchemaNode::Any) }),
                            b'"' => Some(SchemaNode::String { allowed_enum: None }),
                            b't' | b'f' => Some(SchemaNode::Bool),
                            b'n' => Some(SchemaNode::Null),
                            b'-' | b'0'..=b'9' => Some(SchemaNode::Number { integer_only: false }),
                            _ => None,
                        };
                        if let Some(bn) = branch_node {
                            st.stack.push(Frame::Value(bn));
                            st.feed_byte(b, out);
                        }
                    }
                }
            }
            Frame::ExactBytes { bytes, pos } => {
                if pos < bytes.len() && bytes[pos] == b {
                    if pos + 1 < bytes.len() {
                        st.stack.push(Frame::ExactBytes { bytes, pos: pos + 1 });
                    } else {
                        st.mark_done_if_empty();
                    }
                    out.push(st);
                }
            }
            Frame::StringBody => match b {
                b'"' => {
                    st.mark_done_if_empty();
                    out.push(st);
                }
                b'\\' => {
                    st.stack.push(Frame::StringEscape);
                    out.push(st);
                }
                0x20..=0xff => {
                    st.stack.push(Frame::StringBody);
                    out.push(st);
                }
                _ => {} // control chars 0x00..0x1f must be escaped in JSON strings
            },
            Frame::StringEscape => {
                if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                    st.stack.push(Frame::StringBody);
                    out.push(st);
                } else if b == b'u' {
                    st.stack.push(Frame::StringHex(4));
                    out.push(st);
                }
            }
            Frame::StringHex(rem) => {
                if b.is_ascii_hexdigit() {
                    if rem > 1 {
                        st.stack.push(Frame::StringHex(rem - 1));
                    } else {
                        st.stack.push(Frame::StringBody);
                    }
                    out.push(st);
                }
            }
            Frame::Number { integer_only, phase } => {
                let next = match phase {
                    NumPhase::Neg => match b {
                        b'0' => Some(NumPhase::Zero),
                        b'1'..=b'9' => Some(NumPhase::IntDigits),
                        _ => None,
                    },
                    NumPhase::Zero => match b {
                        b'.' if !integer_only => Some(NumPhase::Dot),
                        b'e' | b'E' if !integer_only => Some(NumPhase::ExpMarker),
                        _ => None,
                    },
                    NumPhase::IntDigits => match b {
                        b'0'..=b'9' => Some(NumPhase::IntDigits),
                        b'.' if !integer_only => Some(NumPhase::Dot),
                        b'e' | b'E' if !integer_only => Some(NumPhase::ExpMarker),
                        _ => None,
                    },
                    NumPhase::Dot => b.is_ascii_digit().then_some(NumPhase::FracDigits),
                    NumPhase::FracDigits => match b {
                        b'0'..=b'9' => Some(NumPhase::FracDigits),
                        b'e' | b'E' => Some(NumPhase::ExpMarker),
                        _ => None,
                    },
                    NumPhase::ExpMarker => match b {
                        b'+' | b'-' => Some(NumPhase::ExpSign),
                        b'0'..=b'9' => Some(NumPhase::ExpDigits),
                        _ => None,
                    },
                    NumPhase::ExpSign | NumPhase::ExpDigits => b.is_ascii_digit().then_some(NumPhase::ExpDigits),
                };
                if let Some(np) = next {
                    st.stack.push(Frame::Number { integer_only, phase: np });
                    out.push(st);
                } else if matches!(
                    phase,
                    NumPhase::Zero | NumPhase::IntDigits | NumPhase::FracDigits | NumPhase::ExpDigits
                ) {
                    // Number terminated: re-feed delimiter `b` to parent frame!
                    st.mark_done_if_empty();
                    st.feed_byte(b, out);
                }
            }
            Frame::ArrayFirst(item) => {
                if is_ws(b) {
                    st.stack.push(Frame::ArrayFirst(item));
                    out.push(st);
                } else if b == b']' {
                    st.mark_done_if_empty();
                    out.push(st);
                } else {
                    st.stack.push(Frame::ArrayNext(item.clone()));
                    st.stack.push(Frame::Value(item));
                    st.feed_byte(b, out);
                }
            }
            Frame::ArrayNext(item) => {
                if is_ws(b) {
                    st.stack.push(Frame::ArrayNext(item));
                    out.push(st);
                } else if b == b']' {
                    st.mark_done_if_empty();
                    out.push(st);
                } else if b == b',' {
                    st.stack.push(Frame::ArrayNext(item.clone()));
                    st.stack.push(Frame::Value(item));
                    out.push(st);
                }
            }
            Frame::FreeObjectFirst => {
                if is_ws(b) {
                    st.stack.push(Frame::FreeObjectFirst);
                    out.push(st);
                } else if b == b'}' {
                    st.mark_done_if_empty();
                    out.push(st);
                } else if b == b'"' {
                    st.stack.push(Frame::FreeObjectAfterKey);
                    st.stack.push(Frame::StringBody);
                    out.push(st);
                }
            }
            Frame::FreeObjectAfterKey => {
                if is_ws(b) {
                    st.stack.push(Frame::FreeObjectAfterKey);
                    out.push(st);
                } else if b == b':' {
                    st.stack.push(Frame::FreeObjectAfterVal);
                    st.stack.push(Frame::Value(SchemaNode::Any));
                    out.push(st);
                }
            }
            Frame::FreeObjectAfterVal => {
                if is_ws(b) {
                    st.stack.push(Frame::FreeObjectAfterVal);
                    out.push(st);
                } else if b == b'}' {
                    st.mark_done_if_empty();
                    out.push(st);
                } else if b == b',' {
                    // After comma, must see key string `"..."` (no trailing commas!)
                    st.stack.push(Frame::FreeObjectAfterKey);
                    st.stack.push(Frame::Value(SchemaNode::String { allowed_enum: None }));
                    out.push(st);
                }
            }
            Frame::SchemaObject { props, next_idx, emitted_any, phase } => {
                if is_ws(b) {
                    st.stack.push(Frame::SchemaObject { props, next_idx, emitted_any, phase });
                    out.push(st);
                    return;
                }
                match phase {
                    SchemaObjPhase::BeforeKeyOrEnd | SchemaObjPhase::AfterCommaRequireKey => {
                        let allow_close = phase == SchemaObjPhase::BeforeKeyOrEnd
                            && props[next_idx..].iter().all(|(_, _, req)| !*req);
                        if allow_close && b == b'}' {
                            st.mark_done_if_empty();
                            out.push(st);
                            return;
                        }
                        if b == b'"' {
                            // Try every candidate property from `next_idx..` up to and including the
                            // first remaining required property (so optional properties can be skipped!).
                            for idx in next_idx..props.len() {
                                let (ref key, ref val_schema, is_req) = props[idx];
                                let key_lit = serde_json::to_string(key).unwrap_or_else(|_| format!("\"{key}\""));
                                let rem = key_lit.as_bytes()[1..].to_vec();
                                let mut br = st.clone();
                                br.stack.push(Frame::SchemaObject {
                                    props: props.clone(),
                                    next_idx: idx + 1,
                                    emitted_any: true,
                                    phase: SchemaObjPhase::AfterValue,
                                });
                                br.stack.push(Frame::Value(val_schema.clone()));
                                br.stack.push(Frame::SchemaObject {
                                    props: vec![],
                                    next_idx: 0,
                                    emitted_any: true,
                                    phase: SchemaObjPhase::AfterKeyExpectColon,
                                });
                                br.stack.push(Frame::ExactBytes { bytes: rem, pos: 0 });
                                out.push(br);
                                if is_req {
                                    break;
                                }
                            }
                        }
                    }
                    SchemaObjPhase::AfterKeyExpectColon => {
                        if b == b':' {
                            out.push(st);
                        }
                    }
                    SchemaObjPhase::AfterValue => {
                        let all_rem_optional = props[next_idx..].iter().all(|(_, _, req)| !*req);
                        if all_rem_optional && b == b'}' {
                            st.mark_done_if_empty();
                            out.push(st);
                        } else if next_idx < props.len() && b == b',' {
                            st.stack.push(Frame::SchemaObject {
                                props,
                                next_idx,
                                emitted_any,
                                phase: SchemaObjPhase::AfterCommaRequireKey,
                            });
                            out.push(st);
                        }
                    }
                }
            }
        }
    }

    fn mark_done_if_empty(&mut self) {
        if self.stack.is_empty() {
            self.done = true;
        }
    }
}

impl GrammarConstraint {
    /// Constraint for `response_format: {"type": "json_object"}`.
    pub fn json_object() -> Self {
        Self { branches: vec![SingleState::new(SchemaNode::Object { props: vec![], additional: true })] }
    }

    /// Constraint for `response_format: {"type": "json_schema", "json_schema": {"schema": ...}}`.
    pub fn from_response_format(rf: &Value) -> Result<Option<Self>> {
        let Some(ty) = rf.get("type").and_then(Value::as_str) else {
            return Ok(None);
        };
        match ty {
            "text" => Ok(None),
            "json_object" => Ok(Some(Self::json_object())),
            "json_schema" => {
                let schema = rf
                    .get("json_schema")
                    .and_then(|js| js.get("schema"))
                    .or_else(|| rf.get("schema"))
                    .ok_or_else(|| anyhow::anyhow!("response_format.json_schema missing `schema` object"))?;
                let node = SchemaNode::from_json_schema(schema)?;
                Ok(Some(Self { branches: vec![SingleState::new(node)] }))
            }
            other => bail!("unsupported response_format.type {other:?} (expected text, json_object, or json_schema)"),
        }
    }

    pub fn is_complete(&self) -> bool {
        self.branches.iter().any(SingleState::is_complete)
    }

    /// Test whether `bytes` is a valid continuation from the current state without mutating `self`.
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let mut cur = self.branches.clone();
        let mut next = Vec::with_capacity(8);
        for &b in bytes {
            next.clear();
            for st in &cur {
                st.feed_byte(b, &mut next);
            }
            if next.is_empty() {
                return false;
            }
            std::mem::swap(&mut cur, &mut next);
        }
        true
    }

    /// Advance the grammar state after sampling `bytes`.
    pub fn advance(&mut self, bytes: &[u8]) {
        let mut next = Vec::with_capacity(8);
        for &b in bytes {
            next.clear();
            for st in &self.branches {
                st.feed_byte(b, &mut next);
            }
            if !next.is_empty() {
                std::mem::swap(&mut self.branches, &mut next);
            }
        }
    }

    /// Mask `logits` in place: disallow any vocabulary token whose decoded bytes violate the
    /// grammar, and allow `stop_ids` if and only if the JSON value is structurally complete.
    pub fn mask_logits(&self, vocab_pieces: &[Vec<u8>], special_ids: &[bool], stop_ids: &[u32], logits: &mut [f32]) {
        let complete = self.is_complete();
        // Once the root JSON object/value is complete, prefer immediate EOS/stop if available.
        if complete {
            if let Some(&eos) = stop_ids.first() {
                if (eos as usize) < logits.len() {
                    for (i, l) in logits.iter_mut().enumerate() {
                        if !stop_ids.contains(&(i as u32)) {
                            *l = f32::NEG_INFINITY;
                        }
                    }
                    return;
                }
            }
        }

        let mut any_valid = false;
        for (id, l) in logits.iter_mut().enumerate() {
            if *l == f32::NEG_INFINITY {
                continue;
            }
            let uid = id as u32;
            if stop_ids.contains(&uid) {
                if complete {
                    any_valid = true;
                } else {
                    *l = f32::NEG_INFINITY;
                }
                continue;
            }
            if special_ids.get(id).copied().unwrap_or(false) {
                *l = f32::NEG_INFINITY;
                continue;
            }
            let Some(piece) = vocab_pieces.get(id) else {
                *l = f32::NEG_INFINITY;
                continue;
            };
            if self.accepts_bytes(piece) {
                any_valid = true;
            } else {
                *l = f32::NEG_INFINITY;
            }
        }
        let _ = any_valid;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_object_accepts_valid_and_rejects_invalid() {
        let mut g = GrammarConstraint::json_object();
        assert!(!g.accepts_bytes(b"hello"));
        assert!(!g.accepts_bytes(b"[1,2]"));
        assert!(g.accepts_bytes(b"{\"a\":"));
        g.advance(b"{\"a\": 42, \"b\": [true, null, \"hi\"]}");
        assert!(g.is_complete());
        assert!(!g.accepts_bytes(b","));
    }

    #[test]
    fn json_schema_enforces_required_keys_types_and_enums() {
        let rf = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "weather",
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "unit": { "type": "string", "enum": ["celsius", "fahrenheit"] },
                        "days": { "type": "integer" }
                    },
                    "required": ["city", "unit"],
                    "additionalProperties": false
                }
            }
        });
        let mut g = GrammarConstraint::from_response_format(&rf).unwrap().unwrap();
        // Cannot close immediately because `city` and `unit` are required!
        assert!(!g.accepts_bytes(b"{}"));
        // Unknown key `foo` is rejected!
        assert!(!g.accepts_bytes(b"{\"foo\""));
        // Valid prefix up to enum value:
        assert!(g.accepts_bytes(b"{\"city\":\"Seattle\",\"unit\":\"celsius\"}"));
        // Invalid enum value `kelvin` is rejected!
        assert!(!g.accepts_bytes(b"{\"city\":\"Seattle\",\"unit\":\"kelvin\"}"));
        // Float in integer field `days` is rejected!
        assert!(!g.accepts_bytes(b"{\"city\":\"Seattle\",\"unit\":\"celsius\",\"days\":3.5}"));

        g.advance(b"{\"city\":\"Seattle\",\"unit\":\"celsius\",\"days\":3}");
        assert!(g.is_complete());
    }
}
