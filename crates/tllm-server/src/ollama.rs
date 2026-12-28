//! Ollama-compatible HTTP API surface for TueriDev & Desktop Mode.
//!
//! Mounted automatically when `server.mode == RunMode::Desktop` or `server.ollama_compat == true`:
//! - `GET  /api/version`
//! - `GET  /api/tags`
//! - `GET  /api/ps`
//! - `POST /api/show`
//! - `POST /api/chat`       (NDJSON streaming by default, or single JSON when `stream: false`)
//! - `POST /api/generate`   (NDJSON streaming by default, or single JSON when `stream: false`)
//! - `POST /api/embed`      (batch embeddings)
//! - `POST /api/embeddings` (legacy single-prompt embeddings)
//! - `POST /api/pull`       (enforces strict Strata/LocalMaxxer allowlist in Desktop Mode)

use std::convert::Infallible;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use tllm_core::config::{hash_api_key, RunMode};
use tllm_core::desktop::{resolve_desktop_source, validate_desktop_source, DesktopGpu, DesktopHardware};
use tllm_core::grammar::GrammarConstraint;
use tllm_core::sampler::SamplingParams;
use tllm_core::template::RenderOptions;
use tllm_core::toolparse::Delta;
use tllm_hub::{Hub, HubConfig, ModelRef};
use tokio::sync::mpsc;

use crate::api::{EmbedInput, StopField};
use crate::gen::{self, GenSpec, Out, Usage};
use crate::{AppState, ModelRuntime, Tenant, TenantAuth};

/// Ollama-style JSON error response (`{"error": "..."}`).
#[derive(Debug)]
pub struct OllamaError {
    status: StatusCode,
    message: String,
}

impl OllamaError {
    fn new(status: StatusCode, msg: impl Into<String>) -> Self {
        Self { status, message: msg.into() }
    }
    fn bad_request(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, msg)
    }
    fn not_found(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, msg)
    }
    fn forbidden(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, msg)
    }
    fn internal(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, msg)
    }
}

impl IntoResponse for OllamaError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "error": self.message }))).into_response()
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Pure-Rust UTC RFC-3339 formatter (`YYYY-MM-DDTHH:MM:SSZ`) from Unix seconds.
fn format_rfc3339(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
    // Howard Hinnant's civil-from-days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

fn model_digest(m: &ModelRuntime) -> String {
    let hashed = hash_api_key(&format!("{}:{}", m.name, m.source));
    hashed.strip_prefix("sha256:").unwrap_or(&hashed).to_string()
}

fn extract_quant(source: &str) -> String {
    if let Some((_, q)) = source.rsplit_once(':') {
        if !q.is_empty() && !q.contains('/') {
            return q.to_string();
        }
    }
    "unknown".into()
}

fn model_details(m: &ModelRuntime) -> Value {
    let family = m.arch.name();
    json!({
        "parent_model": "",
        "format": "gguf",
        "family": family,
        "families": [family],
        "parameter_size": "",
        "quantization_level": extract_quant(&m.source),
    })
}

fn lookup_model(st: &AppState, name: Option<&str>, auth: &TenantAuth) -> Result<Arc<ModelRuntime>, OllamaError> {
    let m = st.model(name).map_err(|_| {
        let label = name.unwrap_or("<default>");
        OllamaError::not_found(format!("model {label:?} not found; see GET /api/tags"))
    })?;
    if !auth.can_use_model(&m.name) {
        return Err(OllamaError::forbidden(format!("API key is not authorized for model {:?}", m.name)));
    }
    Ok(m)
}

fn ndjson_response(rx: mpsc::UnboundedReceiver<Value>) -> Response {
    let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(rx).map(|v| {
        let mut line = v.to_string();
        line.push('\n');
        Ok::<_, Infallible>(axum::body::Bytes::from(line))
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .body(Body::from_stream(stream))
        .unwrap()
}

// ---------------------------------------------------------------------------
// GET /api/version, /api/tags, /api/ps, POST /api/show
// ---------------------------------------------------------------------------

pub async fn version() -> Json<Value> {
    Json(json!({ "version": concat!(env!("CARGO_PKG_VERSION"), "-tuerillm") }))
}

pub async fn tags(State(st): State<Arc<AppState>>) -> Json<Value> {
    let models: Vec<Value> = st
        .models
        .values()
        .map(|m| {
            json!({
                "name": m.name,
                "model": m.name,
                "modified_at": format_rfc3339(m.created),
                "size": 0u64,
                "digest": model_digest(m),
                "details": model_details(m),
            })
        })
        .collect();
    Json(json!({ "models": models }))
}

pub async fn ps(State(st): State<Arc<AppState>>) -> Json<Value> {
    let expires = format_rfc3339(now_unix_secs() + 300);
    let models: Vec<Value> = st
        .models
        .values()
        .map(|m| {
            let running: u64 = m.replicas.iter().map(|r| r.stats.running.load(Relaxed)).sum();
            let waiting: u64 = m.replicas.iter().map(|r| r.stats.waiting.load(Relaxed)).sum();
            json!({
                "name": m.name,
                "model": m.name,
                "size": 0u64,
                "digest": model_digest(m),
                "details": model_details(m),
                "expires_at": expires,
                "size_vram": 0u64,
                "running_requests": running,
                "waiting_requests": waiting,
            })
        })
        .collect();
    Json(json!({ "models": models }))
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct ShowRequest {
    pub name: Option<String>,
    pub model: Option<String>,
}

pub async fn show(
    State(st): State<Arc<AppState>>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<ShowRequest>,
) -> Result<Json<Value>, OllamaError> {
    let wanted = req.name.as_deref().or(req.model.as_deref());
    let m = lookup_model(&st, wanted, &auth)?;
    let template = if m.template.is_some() { "{{ .Prompt }}" } else { "{{ .System }}\n{{ .Prompt }}" };
    Ok(Json(json!({
        "modelfile": format!("# TueriLLM model: {}\nFROM {}\n", m.name, m.source),
        "parameters": format!("num_ctx {}", m.max_context),
        "template": template,
        "details": model_details(&m),
        "model_info": {
            "general.architecture": m.arch.name(),
            "tuerillm.kind": m.kind.as_str(),
            "tuerillm.max_context": m.max_context,
            "tuerillm.source": m.source,
            "tuerillm.replicas": m.replicas.len(),
        },
    })))
}

// ---------------------------------------------------------------------------
// Shared Ollama options & prompt helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct OllamaOptions {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub num_predict: Option<i32>,
    pub num_ctx: Option<u32>,
    pub repeat_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Option<StopField>,
}

fn sampling_from_options(opts: Option<&OllamaOptions>) -> Result<SamplingParams, OllamaError> {
    let mut p = SamplingParams::default();
    let Some(o) = opts else { return Ok(p) };
    if let Some(t) = o.temperature {
        if !(0.0..=2.0).contains(&t) {
            return Err(OllamaError::bad_request("options.temperature must be between 0 and 2"));
        }
        p.temperature = t;
    }
    if let Some(v) = o.top_p {
        p.top_p = v.clamp(0.0, 1.0);
    }
    if let Some(k) = o.top_k {
        p.top_k = k;
    }
    if let Some(mp) = o.min_p {
        p.min_p = mp;
    }
    if let Some(rp) = o.repeat_penalty {
        p.repetition_penalty = rp;
    }
    if let Some(pp) = o.presence_penalty {
        p.presence_penalty = pp;
    }
    if let Some(fp) = o.frequency_penalty {
        p.frequency_penalty = fp;
    }
    p.seed = o.seed;
    Ok(p)
}

fn stop_from_options(opts: Option<OllamaOptions>) -> (Vec<String>, Option<usize>) {
    let Some(o) = opts else { return (vec![], None) };
    let stop = match o.stop {
        Some(StopField::One(s)) => vec![s],
        Some(StopField::Many(v)) => v,
        None => vec![],
    };
    let num_predict = o.num_predict.and_then(|n| (n > 0).then_some(n as usize));
    (stop, num_predict)
}

fn grammar_from_format(format: Option<&Value>) -> Result<Option<GrammarConstraint>, OllamaError> {
    let Some(fmt) = format else { return Ok(None) };
    if fmt.as_str() == Some("json") {
        let rf = json!({ "type": "json_object" });
        return GrammarConstraint::from_response_format(&rf).map_err(|e| OllamaError::bad_request(e.to_string()));
    }
    if fmt.is_object() {
        let rf = json!({
            "type": "json_schema",
            "json_schema": { "name": "ollama_format", "schema": fmt }
        });
        return GrammarConstraint::from_response_format(&rf).map_err(|e| OllamaError::bad_request(e.to_string()));
    }
    Ok(None)
}

fn content_text(c: Option<&Value>) -> String {
    match c {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join("")
        }
        _ => String::new(),
    }
}

fn build_chat_prompt(model: &ModelRuntime, messages: &Value, opts: &RenderOptions) -> Result<Vec<u32>, OllamaError> {
    let text = match &model.template {
        Some(t) => t.render(messages, opts).map_err(|e| OllamaError::bad_request(e.to_string()))?,
        None => {
            let mut s = String::new();
            for m in messages.as_array().into_iter().flatten() {
                let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
                let content = content_text(m.get("content"));
                s.push_str(&format!("{role}: {content}\n"));
            }
            s.push_str("assistant:");
            s
        }
    };
    let bos_text = model.tokenizer.bos.map(|b| model.tokenizer.decode(&[b], false)).unwrap_or_default();
    let add_bos = model.tokenizer.add_bos && (bos_text.is_empty() || !text.starts_with(&bos_text));
    model.tokenizer.encode(&text, add_bos, true).map_err(|e| OllamaError::internal(e.to_string()))
}

// ---------------------------------------------------------------------------
// POST /api/chat
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct OllamaChatRequest {
    pub model: Option<String>,
    pub messages: Vec<Value>,
    pub stream: Option<bool>,
    pub options: Option<OllamaOptions>,
    pub tools: Option<Vec<Value>>,
    pub format: Option<Value>,
    pub keep_alive: Option<Value>,
}

pub async fn chat(
    State(st): State<Arc<AppState>>,
    Extension(tenant): Extension<Tenant>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<OllamaChatRequest>,
) -> Result<Response, OllamaError> {
    let model = lookup_model(&st, req.model.as_deref(), &auth)?;
    if !model.kind.is_chat_compatible() {
        return Err(OllamaError::bad_request(format!(
            "{} is a {} model and cannot serve /api/chat",
            model.name,
            model.kind.as_str()
        )));
    }
    if req.messages.is_empty() {
        return Err(OllamaError::bad_request("messages must not be empty"));
    }
    let stream = req.stream.unwrap_or(true);
    let params = sampling_from_options(req.options.as_ref())?;
    let grammar = grammar_from_format(req.format.as_ref())?;
    let (stop, num_predict) = stop_from_options(req.options);
    let tools_val = req.tools.filter(|t| !t.is_empty()).map(Value::Array);
    let render_opts = RenderOptions { add_generation_prompt: true, tools: tools_val.clone(), ..Default::default() };
    let prompt = build_chat_prompt(&model, &Value::Array(req.messages), &render_opts)?;
    let cap = st.config.limits.max_tokens_cap as usize;
    let max_tokens = num_predict.unwrap_or(cap).min(cap).min(model.max_context.saturating_sub(prompt.len()));
    if max_tokens == 0 {
        return Err(OllamaError::bad_request("prompt fills the model context"));
    }
    let spec = GenSpec {
        tenant: tenant.0.clone(),
        prompt,
        params,
        max_tokens,
        stop,
        ignore_eos: false,
        tools: tools_val,
        grammar,
        embed_overrides: vec![],
        raw: false,
    };
    let started = Instant::now();
    let mut rx = gen::start(&model, spec);

    if stream {
        let (tx, out_rx) = mpsc::unbounded_channel::<Value>();
        let model_name = model.name.clone();
        let st2 = st.clone();
        let tname = tenant.0.clone();
        tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                let ts = format_rfc3339(now_unix_secs());
                match ev {
                    Out::Delta(Delta::Content(s)) => {
                        let _ = tx.send(json!({
                            "model": model_name,
                            "created_at": ts,
                            "message": { "role": "assistant", "content": s },
                            "done": false,
                        }));
                    }
                    Out::Delta(Delta::Reasoning(s)) => {
                        let _ = tx.send(json!({
                            "model": model_name,
                            "created_at": ts,
                            "message": { "role": "assistant", "content": "", "thinking": s },
                            "done": false,
                        }));
                    }
                    Out::Delta(Delta::ToolCall { name, arguments, .. }) => {
                        let args_val: Value = serde_json::from_str(&arguments).unwrap_or_else(|_| json!({}));
                        let _ = tx.send(json!({
                            "model": model_name,
                            "created_at": ts,
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{ "function": { "name": name, "arguments": args_val } }],
                            },
                            "done": false,
                        }));
                    }
                    Out::Done(usage, reason) => {
                        st2.record_tokens(&tname, usage.total_tokens as u64);
                        let _ = tx.send(json!({
                            "model": model_name,
                            "created_at": ts,
                            "message": { "role": "assistant", "content": "" },
                            "done": true,
                            "done_reason": reason,
                            "total_duration": started.elapsed().as_nanos() as u64,
                            "prompt_eval_count": usage.prompt_tokens,
                            "eval_count": usage.completion_tokens,
                        }));
                    }
                    Out::Error(e) => {
                        let _ = tx.send(json!({ "error": e }));
                    }
                    Out::Logprob { .. } => {}
                }
            }
        });
        return Ok(ndjson_response(out_rx));
    }

    let mut content = String::new();
    let mut thinking = String::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut usage = Usage::default();
    let mut done_reason = "stop";
    while let Some(ev) = rx.recv().await {
        match ev {
            Out::Delta(Delta::Content(s)) => content.push_str(&s),
            Out::Delta(Delta::Reasoning(s)) => thinking.push_str(&s),
            Out::Delta(Delta::ToolCall { name, arguments, .. }) => {
                let args_val: Value = serde_json::from_str(&arguments).unwrap_or_else(|_| json!({}));
                tool_calls.push(json!({ "function": { "name": name, "arguments": args_val } }));
            }
            Out::Done(u, r) => {
                usage = u;
                done_reason = r;
            }
            Out::Error(e) => return Err(OllamaError::new(StatusCode::SERVICE_UNAVAILABLE, e)),
            Out::Logprob { .. } => {}
        }
    }
    st.record_tokens(&tenant.0, usage.total_tokens as u64);
    let mut msg = json!({ "role": "assistant", "content": content });
    if !thinking.is_empty() {
        msg["thinking"] = json!(thinking);
    }
    if !tool_calls.is_empty() {
        msg["tool_calls"] = Value::Array(tool_calls);
    }
    Ok(Json(json!({
        "model": model.name,
        "created_at": format_rfc3339(now_unix_secs()),
        "message": msg,
        "done": true,
        "done_reason": done_reason,
        "total_duration": started.elapsed().as_nanos() as u64,
        "prompt_eval_count": usage.prompt_tokens,
        "eval_count": usage.completion_tokens,
    }))
    .into_response())
}

// ---------------------------------------------------------------------------
// POST /api/generate
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct OllamaGenerateRequest {
    pub model: Option<String>,
    pub prompt: String,
    pub system: Option<String>,
    pub raw: Option<bool>,
    pub stream: Option<bool>,
    pub options: Option<OllamaOptions>,
    pub format: Option<Value>,
    pub keep_alive: Option<Value>,
}

pub async fn generate(
    State(st): State<Arc<AppState>>,
    Extension(tenant): Extension<Tenant>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<OllamaGenerateRequest>,
) -> Result<Response, OllamaError> {
    let model = lookup_model(&st, req.model.as_deref(), &auth)?;
    if !model.kind.is_chat_compatible() {
        return Err(OllamaError::bad_request(format!(
            "{} is a {} model and cannot serve /api/generate",
            model.name,
            model.kind.as_str()
        )));
    }
    let stream = req.stream.unwrap_or(true);
    let params = sampling_from_options(req.options.as_ref())?;
    let grammar = grammar_from_format(req.format.as_ref())?;
    let (stop, num_predict) = stop_from_options(req.options);
    let raw_mode = req.raw.unwrap_or(false) || (model.template.is_none() && req.system.is_none());
    let prompt = if raw_mode {
        model
            .tokenizer
            .encode(&req.prompt, model.tokenizer.add_bos, false)
            .map_err(|e| OllamaError::internal(e.to_string()))?
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = req.system.filter(|s| !s.is_empty()) {
            msgs.push(json!({ "role": "system", "content": sys }));
        }
        msgs.push(json!({ "role": "user", "content": req.prompt }));
        build_chat_prompt(
            &model,
            &Value::Array(msgs),
            &RenderOptions { add_generation_prompt: true, ..Default::default() },
        )?
    };
    let cap = st.config.limits.max_tokens_cap as usize;
    let max_tokens = num_predict.unwrap_or(cap).min(cap).min(model.max_context.saturating_sub(prompt.len()));
    if max_tokens == 0 {
        return Err(OllamaError::bad_request("prompt fills the model context"));
    }
    let spec = GenSpec {
        tenant: tenant.0.clone(),
        prompt,
        params,
        max_tokens,
        stop,
        ignore_eos: false,
        tools: None,
        grammar,
        embed_overrides: vec![],
        raw: raw_mode,
    };
    let started = Instant::now();
    let mut rx = gen::start(&model, spec);

    if stream {
        let (tx, out_rx) = mpsc::unbounded_channel::<Value>();
        let model_name = model.name.clone();
        let st2 = st.clone();
        let tname = tenant.0.clone();
        tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                let ts = format_rfc3339(now_unix_secs());
                match ev {
                    Out::Delta(Delta::Content(s)) => {
                        let _ = tx.send(json!({
                            "model": model_name,
                            "created_at": ts,
                            "response": s,
                            "done": false,
                        }));
                    }
                    Out::Delta(Delta::Reasoning(s)) => {
                        let _ = tx.send(json!({
                            "model": model_name,
                            "created_at": ts,
                            "response": "",
                            "thinking": s,
                            "done": false,
                        }));
                    }
                    Out::Done(usage, reason) => {
                        st2.record_tokens(&tname, usage.total_tokens as u64);
                        let _ = tx.send(json!({
                            "model": model_name,
                            "created_at": ts,
                            "response": "",
                            "done": true,
                            "done_reason": reason,
                            "total_duration": started.elapsed().as_nanos() as u64,
                            "prompt_eval_count": usage.prompt_tokens,
                            "eval_count": usage.completion_tokens,
                        }));
                    }
                    Out::Error(e) => {
                        let _ = tx.send(json!({ "error": e }));
                    }
                    _ => {}
                }
            }
        });
        return Ok(ndjson_response(out_rx));
    }

    let mut response = String::new();
    let mut usage = Usage::default();
    let mut done_reason = "stop";
    while let Some(ev) = rx.recv().await {
        match ev {
            Out::Delta(Delta::Content(s)) => response.push_str(&s),
            Out::Done(u, r) => {
                usage = u;
                done_reason = r;
            }
            Out::Error(e) => return Err(OllamaError::new(StatusCode::SERVICE_UNAVAILABLE, e)),
            _ => {}
        }
    }
    st.record_tokens(&tenant.0, usage.total_tokens as u64);
    Ok(Json(json!({
        "model": model.name,
        "created_at": format_rfc3339(now_unix_secs()),
        "response": response,
        "done": true,
        "done_reason": done_reason,
        "total_duration": started.elapsed().as_nanos() as u64,
        "prompt_eval_count": usage.prompt_tokens,
        "eval_count": usage.completion_tokens,
    }))
    .into_response())
}

// ---------------------------------------------------------------------------
// POST /api/embed & POST /api/embeddings
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct OllamaEmbedRequest {
    pub model: Option<String>,
    pub input: EmbedInput,
}

pub async fn embed(
    State(st): State<Arc<AppState>>,
    Extension(tenant): Extension<Tenant>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<OllamaEmbedRequest>,
) -> Result<Json<Value>, OllamaError> {
    let model = lookup_model(&st, req.model.as_deref(), &auth)?;
    if !model.kind.is_bert_family() {
        return Err(OllamaError::bad_request(format!(
            "{} is a {} model; pick an embedding model from /api/tags",
            model.name,
            model.kind.as_str()
        )));
    }
    let enc = |s: &str| {
        model.tokenizer.encode(s, model.tokenizer.add_bos, false).map_err(|e| OllamaError::internal(e.to_string()))
    };
    let inputs: Vec<Vec<u32>> = match req.input {
        EmbedInput::One(s) => vec![enc(&s)?],
        EmbedInput::Many(v) => v.iter().map(|s| enc(s)).collect::<Result<_, _>>()?,
        EmbedInput::Tokens(t) => vec![t],
        EmbedInput::ManyTokens(t) => t,
    };
    if inputs.is_empty() || inputs.len() > 2048 {
        return Err(OllamaError::bad_request("input must have between 1 and 2048 items"));
    }
    let n_tokens: usize = inputs.iter().map(Vec::len).sum();
    st.record_tokens(&tenant.0, n_tokens as u64);
    let vecs = model.pick_replica().embed(inputs).await.map_err(|e| OllamaError::internal(e.to_string()))?;
    Ok(Json(json!({
        "model": model.name,
        "embeddings": vecs,
        "prompt_eval_count": n_tokens,
    })))
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct OllamaLegacyEmbeddingsRequest {
    pub model: Option<String>,
    pub prompt: Option<String>,
    pub input: Option<String>,
}

pub async fn embeddings(
    State(st): State<Arc<AppState>>,
    Extension(tenant): Extension<Tenant>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<OllamaLegacyEmbeddingsRequest>,
) -> Result<Json<Value>, OllamaError> {
    let model = lookup_model(&st, req.model.as_deref(), &auth)?;
    if !model.kind.is_bert_family() {
        return Err(OllamaError::bad_request(format!(
            "{} is a {} model; pick an embedding model from /api/tags",
            model.name,
            model.kind.as_str()
        )));
    }
    let text = req.prompt.or(req.input).ok_or_else(|| OllamaError::bad_request("prompt is required"))?;
    let tokens = model
        .tokenizer
        .encode(&text, model.tokenizer.add_bos, false)
        .map_err(|e| OllamaError::internal(e.to_string()))?;
    st.record_tokens(&tenant.0, tokens.len() as u64);
    let mut vecs = model.pick_replica().embed(vec![tokens]).await.map_err(|e| OllamaError::internal(e.to_string()))?;
    let embedding = vecs.pop().unwrap_or_default();
    Ok(Json(json!({ "embedding": embedding })))
}

// ---------------------------------------------------------------------------
// POST /api/pull
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct OllamaPullRequest {
    pub name: Option<String>,
    pub model: Option<String>,
    pub stream: Option<bool>,
}

pub async fn pull(
    State(st): State<Arc<AppState>>,
    Json(req): Json<OllamaPullRequest>,
) -> Result<Response, OllamaError> {
    let raw_target = req
        .name
        .or(req.model)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| OllamaError::bad_request("missing required `name` or `model` field"))?;

    let stream = req.stream.unwrap_or(true);
    let is_desktop = st.config.server.mode == RunMode::Desktop;

    // Enforce the strict Strata/LocalMaxxer allowlist whenever Desktop Mode is active.
    let resolved_ref_str = if is_desktop {
        validate_desktop_source(&raw_target).map_err(|e| OllamaError::bad_request(e.to_string()))?;
        let extra_gpus: Vec<DesktopGpu> = st.gpus.iter().map(DesktopGpu::from).collect();
        let hw = DesktopHardware::detect(&st.config.cache_dir(), extra_gpus);
        resolve_desktop_source(&raw_target, &hw).map_err(|e| OllamaError::bad_request(e.to_string()))?
    } else {
        raw_target.clone()
    };

    // If the exact requested model is already loaded in memory, report success cleanly.
    if st.models.contains_key(&raw_target) || st.models.contains_key(&resolved_ref_str) {
        return Ok(pull_already_ready_response(&resolved_ref_str, stream));
    }

    if st.config.hub.offline {
        return Err(OllamaError::bad_request(
            "hub.offline is enabled; cannot pull models from the network in offline mode",
        ));
    }

    let model_ref = ModelRef::parse(&resolved_ref_str).map_err(|e| OllamaError::bad_request(e.to_string()))?;
    let hub_cfg = HubConfig {
        endpoint: st.config.hub.endpoint.clone(),
        token: st.config.hf_token(),
        cache_dir: st.config.cache_dir(),
        // Desktop Mode's Strata/LocalMaxxer curated catalog includes 1–3 bit GSQ-RCO packs.
        allow_low_bit: is_desktop || st.config.engine.allow_low_bit || st.config.engine.quant_policy != "strict",
        concurrency: st.config.hub.concurrency.max(1) as usize,
    };
    let hub = Hub::new(hub_cfg).map_err(|e| OllamaError::internal(e.to_string()))?;

    if stream {
        let (tx, out_rx) = mpsc::unbounded_channel::<Value>();
        tokio::spawn(async move {
            let _ = tx.send(json!({ "status": "pulling manifest", "model": resolved_ref_str }));
            let tx_prog = tx.clone();
            match hub
                .pull(&model_ref, move |p| {
                    let _ = tx_prog.send(json!({
                        "status": format!("pulling {}", p.file),
                        "completed": p.downloaded,
                        "total": p.total,
                    }));
                })
                .await
            {
                Ok(local) => {
                    let _ = tx.send(json!({
                        "status": "success",
                        "model": local.model_ref,
                        "quant": local.quant,
                        "total_bytes": local.total_bytes,
                    }));
                }
                Err(e) => {
                    let _ = tx.send(json!({ "error": e.to_string() }));
                }
            }
        });
        return Ok(ndjson_response(out_rx));
    }

    let local =
        hub.pull(&model_ref, |_| {}).await.map_err(|e| OllamaError::new(StatusCode::BAD_GATEWAY, e.to_string()))?;
    Ok(Json(json!({
        "status": "success",
        "model": local.model_ref,
        "quant": local.quant,
        "total_bytes": local.total_bytes,
    }))
    .into_response())
}

fn pull_already_ready_response(model_name: &str, stream: bool) -> Response {
    if stream {
        let (tx, rx) = mpsc::unbounded_channel::<Value>();
        let _ = tx.send(json!({ "status": "pulling manifest", "model": model_name }));
        let _ = tx.send(json!({ "status": "success", "model": model_name }));
        ndjson_response(rx)
    } else {
        Json(json!({ "status": "success", "model": model_name })).into_response()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};
    use tllm_core::arch::ModelKind;
    use tllm_core::config::{Config, RunMode};

    use crate::{build_state, mock_runtime, router};

    async fn serve_ollama(mode: RunMode, ollama_compat: bool) -> String {
        let mut cfg = Config::default();
        cfg.server.mode = mode;
        cfg.server.ollama_compat = ollama_compat;
        cfg.server.default_model = "chat".into();
        let models = vec![
            mock_runtime("chat", ModelKind::Chat, 1),
            mock_runtime("embed", ModelKind::Embedding, 1),
            mock_runtime("qwen4-35b-a3b", ModelKind::Chat, 1),
        ];
        let st = build_state(cfg, models, None).unwrap();
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, router(st)).await.unwrap() });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn server_mode_hides_ollama_routes_by_default() {
        let base = serve_ollama(RunMode::Server, false).await;
        let c = reqwest::Client::new();
        assert_eq!(c.get(format!("{base}/api/version")).send().await.unwrap().status(), 404);
        assert_eq!(c.get(format!("{base}/api/tags")).send().await.unwrap().status(), 404);
    }

    #[tokio::test]
    async fn desktop_mode_version_tags_ps_show() {
        let base = serve_ollama(RunMode::Desktop, false).await;
        let c = reqwest::Client::new();

        let ver: Value = c.get(format!("{base}/api/version")).send().await.unwrap().json().await.unwrap();
        assert_eq!(ver["version"], concat!(env!("CARGO_PKG_VERSION"), "-tuerillm"));

        let tags: Value = c.get(format!("{base}/api/tags")).send().await.unwrap().json().await.unwrap();
        assert_eq!(tags["models"].as_array().unwrap().len(), 3);
        assert_eq!(tags["models"][0]["details"]["format"], "gguf");

        let ps: Value = c.get(format!("{base}/api/ps")).send().await.unwrap().json().await.unwrap();
        assert_eq!(ps["models"].as_array().unwrap().len(), 3);
        assert_eq!(ps["models"][0]["running_requests"], 0);

        let show: Value = c
            .post(format!("{base}/api/show"))
            .json(&json!({ "model": "chat" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(show["details"]["format"], "gguf");
        assert!(show["modelfile"].as_str().unwrap().contains("chat"));

        let missing = c.post(format!("{base}/api/show")).json(&json!({ "name": "nope" })).send().await.unwrap();
        assert_eq!(missing.status(), 404);
    }

    #[tokio::test]
    async fn desktop_mode_chat_non_streaming_and_streaming_ndjson() {
        let base = serve_ollama(RunMode::Desktop, false).await;
        let c = reqwest::Client::new();

        // Non-streaming /api/chat
        let resp: Value = c
            .post(format!("{base}/api/chat"))
            .json(&json!({
                "model": "chat",
                "messages": [{ "role": "user", "content": "hi" }],
                "stream": false,
                "options": { "temperature": 0.0, "num_predict": 5 }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(resp["model"], "chat");
        assert_eq!(resp["done"], true);
        assert_eq!(resp["message"]["role"], "assistant");
        assert_eq!(resp["message"]["content"], ";<=>?");
        assert_eq!(resp["eval_count"], 5);
        assert!(resp["prompt_eval_count"].as_u64().unwrap() > 0);

        // Streaming NDJSON /api/chat (stream: true)
        let raw = c
            .post(format!("{base}/api/chat"))
            .json(&json!({
                "model": "chat",
                "messages": [{ "role": "user", "content": "hi" }],
                "stream": true,
                "options": { "temperature": 0.0, "num_predict": 4 }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(raw.status(), 200);
        assert!(raw.headers().get("content-type").unwrap().to_str().unwrap().contains("application/x-ndjson"));
        let body = raw.text().await.unwrap();
        let lines: Vec<Value> =
            body.lines().filter(|l| !l.is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect();
        assert!(lines.len() >= 2);
        let assembled: String = lines.iter().filter_map(|v| v["message"]["content"].as_str()).collect();
        assert_eq!(assembled, ";<=>");
        let last = lines.last().unwrap();
        assert_eq!(last["done"], true);
        assert_eq!(last["eval_count"], 4);
    }

    #[tokio::test]
    async fn desktop_mode_generate_and_embeddings() {
        let base = serve_ollama(RunMode::Server, true).await;
        let c = reqwest::Client::new();

        // Non-streaming /api/generate
        let gen: Value = c
            .post(format!("{base}/api/generate"))
            .json(&json!({
                "model": "chat",
                "prompt": "hi:",
                "stream": false,
                "options": { "temperature": 0.0, "num_predict": 3 }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(gen["done"], true);
        assert_eq!(gen["response"], ";<=");
        assert_eq!(gen["eval_count"], 3);

        // Streaming /api/generate
        let gen_stream = c
            .post(format!("{base}/api/generate"))
            .json(&json!({
                "model": "chat",
                "prompt": "hi:",
                "stream": true,
                "options": { "temperature": 0.0, "num_predict": 3 }
            }))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        let lines: Vec<Value> =
            gen_stream.lines().filter(|l| !l.is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect();
        let combined: String = lines.iter().filter_map(|v| v["response"].as_str()).collect();
        assert_eq!(combined, ";<=");
        assert_eq!(lines.last().unwrap()["done"], true);

        // /api/embed & /api/embeddings
        let emb: Value = c
            .post(format!("{base}/api/embed"))
            .json(&json!({ "model": "embed", "input": ["alpha", "beta"] }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(emb["embeddings"].as_array().unwrap().len(), 2);

        let legacy: Value = c
            .post(format!("{base}/api/embeddings"))
            .json(&json!({ "model": "embed", "prompt": "alpha" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(!legacy["embedding"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn desktop_mode_pull_rejects_non_allowlisted_repo_and_accepts_curated() {
        let base = serve_ollama(RunMode::Desktop, false).await;
        let c = reqwest::Client::new();

        // Arbitrary HF repo MUST be rejected with 400 Bad Request in Desktop Mode.
        let blocked = c
            .post(format!("{base}/api/pull"))
            .json(&json!({ "name": "meta-llama/Llama-3.3-70B-Instruct", "stream": false }))
            .send()
            .await
            .unwrap();
        assert_eq!(blocked.status(), 400);
        let body: Value = blocked.json().await.unwrap();
        let err = body["error"].as_str().unwrap();
        assert!(err.contains("Desktop Mode") && err.contains("--mode server"));

        // Curated allowlisted model already loaded succeeds cleanly without network.
        let ok = c
            .post(format!("{base}/api/pull"))
            .json(&json!({ "name": "qwen4-35b-a3b", "stream": false }))
            .send()
            .await
            .unwrap();
        assert_eq!(ok.status(), 200);
        let ok_body: Value = ok.json().await.unwrap();
        assert_eq!(ok_body["status"], "success");
    }
}
