//! OpenAI-compatible handlers.
//!
//! Tools work three ways:
//! 1. Client tools (`{"type":"function"}`): the model's calls are returned to the client
//!    as `tool_calls`, exactly like OpenAI.
//! 2. MCP tools (`{"type":"mcp","server_label":"fs"}` or `"*"`): tools from the MCP
//!    servers in the config are offered to the model and executed server-side; the
//!    model sees the results and continues, up to `MAX_TOOL_ROUNDS` rounds.
//! 3. Programmatic tool calls: with MCP tools active and `ptc.enabled`, the model also
//!    gets `run_code`, which runs model-written JavaScript in a sandbox that can call
//!    those tools in loops; only the script's result enters the context.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use futures_util::stream::Stream;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tllm_core::arch::ModelKind;
use tllm_core::sampler::SamplingParams;
use tllm_core::template::RenderOptions;
use tllm_core::toolparse::Delta;
use tllm_tools::{ToolDef, ToolInvoker};
use tokio::sync::mpsc;

use crate::gen::{self, GenSpec, Out, Usage};
use crate::{AppState, ModelRuntime, Tenant};

const MAX_TOOL_ROUNDS: usize = 16;
const RUN_CODE: &str = "run_code";

#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl ApiError {
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self { status, code, message: message.into() }
    }
    pub fn bad_request(m: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", m)
    }
    /// The named model exists but is not served on this endpoint (an embedding model addressed
    /// on /v1/chat/completions, or a chat model on /v1/embeddings). 404 `model_not_found`, the
    /// same as an unknown model — OpenAI-compatible, and gateways' capability-blind warmup/health
    /// sweeps tolerate a 404 (endpoint not applicable for this model) where a 400 reads as a
    /// request failure. The body keeps the helpful "use the other endpoint" hint.
    pub fn wrong_endpoint(m: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "model_not_found", m)
    }
    fn internal(m: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", m)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.status.is_server_error() { "server_error" } else { "invalid_request_error" };
        (self.status, Json(json!({"error": {"message": self.message, "type": kind, "code": self.code}})))
            .into_response()
    }
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub async fn list_models(State(st): State<Arc<AppState>>) -> Json<Value> {
    let data: Vec<Value> = st.models.values().map(|m| model_json(m)).collect();
    Json(json!({"object": "list", "data": data}))
}

pub async fn get_model(State(st): State<Arc<AppState>>, Path(id): Path<String>) -> Result<Json<Value>, ApiError> {
    Ok(Json(model_json(&*st.model(Some(&id))?)))
}

fn model_json(m: &ModelRuntime) -> Value {
    json!({"id": m.name, "object": "model", "created": m.created, "owned_by": "tuerillm",
           "tuerillm": {"arch": m.arch.name(), "kind": if m.kind == ModelKind::Embedding {"embedding"} else {"chat"},
                        "max_context": m.max_context, "replicas": m.replicas.len(), "source": m.source}})
}

pub async fn status(State(st): State<Arc<AppState>>) -> Json<Value> {
    use std::sync::atomic::Ordering::Relaxed;
    let models: Vec<Value> = st
        .models
        .values()
        .map(|m| {
            let reps: Vec<Value> = m
                .replicas
                .iter()
                .map(|r| {
                    json!({"running": r.stats.running.load(Relaxed), "waiting": r.stats.waiting.load(Relaxed),
                                "kv_usage": r.stats.kv_usage_permille.load(Relaxed) as f64 / 1000.0,
                                "generated_tokens": r.stats.generated_tokens.load(Relaxed)})
                })
                .collect();
            json!({"name": m.name, "replicas": reps})
        })
        .collect();
    let mcp: Vec<String> = st.mcp.as_ref().map(|h| h.servers()).unwrap_or_default();
    Json(json!({"version": env!("CARGO_PKG_VERSION"), "uptime_secs": st.started.elapsed().as_secs(),
                "ready": st.ready.load(Relaxed), "models": models, "mcp_servers": mcp}))
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopField {
    One(String),
    Many(Vec<String>),
}

impl StopField {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopField::One(s) => vec![s],
            StopField::Many(v) => v,
        }
    }
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct StreamOptions {
    pub include_usage: bool,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<Value>,
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub max_tokens: Option<u32>,
    pub max_completion_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Option<StopField>,
    pub n: Option<u32>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<u32>,
    pub logit_bias: Option<HashMap<String, f32>>,
    pub response_format: Option<Value>,
    pub reasoning_effort: Option<String>,
    pub chat_template_kwargs: Option<Map<String, Value>>,
    pub user: Option<String>,
    pub parallel_tool_calls: Option<bool>,
}

fn sampling(r: &ChatRequest) -> Result<SamplingParams, ApiError> {
    let mut p = SamplingParams::default();
    if let Some(t) = r.temperature {
        if !(0.0..=2.0).contains(&t) {
            return Err(ApiError::bad_request("temperature must be between 0 and 2"));
        }
        p.temperature = t;
    }
    if let Some(v) = r.top_p {
        p.top_p = v.clamp(0.0, 1.0);
    }
    p.top_k = r.top_k.unwrap_or(0);
    p.min_p = r.min_p.unwrap_or(0.0);
    p.presence_penalty = r.presence_penalty.unwrap_or(0.0);
    p.frequency_penalty = r.frequency_penalty.unwrap_or(0.0);
    p.repetition_penalty = r.repetition_penalty.unwrap_or(1.0);
    p.seed = r.seed;
    if r.logprobs == Some(true) {
        p.top_logprobs = r.top_logprobs.unwrap_or(0).min(20);
    }
    if let Some(b) = &r.logit_bias {
        for (k, v) in b {
            if let Ok(id) = k.parse() {
                p.logit_bias.insert(id, v.clamp(-100.0, 100.0));
            }
        }
    }
    Ok(p)
}

/// Tools the server executes itself for this request.
struct ServerTools {
    defs: Vec<ToolDef>,
    invoker: Option<Arc<dyn ToolInvoker>>,
    ptc: bool,
}

impl ServerTools {
    fn handles(&self, name: &str) -> bool {
        (self.ptc && name == RUN_CODE) || self.defs.iter().any(|d| d.name == name)
    }
}

fn split_tools(st: &AppState, tools: Option<Vec<Value>>) -> Result<(Vec<Value>, ServerTools), ApiError> {
    let mut client = vec![];
    let mut labels: Vec<String> = vec![];
    for t in tools.unwrap_or_default() {
        match t.get("type").and_then(Value::as_str) {
            Some("mcp") => labels.push(t.get("server_label").and_then(Value::as_str).unwrap_or("*").to_string()),
            _ => client.push(t),
        }
    }
    let mut server = ServerTools { defs: vec![], invoker: None, ptc: false };
    if !labels.is_empty() {
        let hub = st.mcp.clone().ok_or_else(|| ApiError::bad_request("this server has no MCP servers configured"))?;
        let all = hub.tools();
        server.defs = all
            .into_iter()
            .filter(|d| labels.iter().any(|l| l == "*" || d.name.starts_with(&format!("{l}__"))))
            .collect();
        server.ptc = st.config.ptc.enabled && cfg!(feature = "ptc");
        server.invoker = Some(hub as Arc<dyn ToolInvoker>);
    }
    Ok((client, server))
}

fn template_tools(client: &[Value], server: &ServerTools) -> Option<Value> {
    let mut all: Vec<Value> = client.to_vec();
    all.extend(server.defs.iter().map(ToolDef::to_openai));
    #[cfg(feature = "ptc")]
    if server.ptc {
        all.push(tllm_tools::ptc::ptc_tool_def_for(&server.defs).to_openai());
    }
    (!all.is_empty()).then_some(Value::Array(all))
}

fn build_prompt(model: &ModelRuntime, messages: &Value, opts: &RenderOptions) -> Result<Vec<u32>, ApiError> {
    let text = match &model.template {
        Some(t) => t.render(messages, opts).map_err(|e| ApiError::bad_request(e.to_string()))?,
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
    model.tokenizer.encode(&text, add_bos, true).map_err(|e| ApiError::internal(e.to_string()))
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

struct Turn {
    content: String,
    reasoning: String,
    calls: Vec<(String, String, String)>, // id, name, args
    logprobs: Vec<Value>,
    usage: Usage,
    finish: &'static str,
}

/// Run one model turn, forwarding text deltas to `sink` (streaming) as they arrive.
async fn run_turn(
    model: &Arc<ModelRuntime>,
    spec: GenSpec,
    sink: Option<&mpsc::UnboundedSender<Value>>,
    mk_chunk: &(dyn Fn(Value, Option<&str>) -> Value + Sync),
    hide_server_calls: &(dyn Fn(&str) -> bool + Sync),
) -> Result<Turn, ApiError> {
    let mut rx = gen::start(model, spec);
    let mut t = Turn {
        content: String::new(),
        reasoning: String::new(),
        calls: vec![],
        logprobs: vec![],
        usage: Usage::default(),
        finish: "stop",
    };
    let mut sent_calls = 0usize;
    while let Some(o) = rx.recv().await {
        match o {
            Out::Delta(Delta::Content(s)) => {
                if let Some(tx) = sink {
                    let _ = tx.send(mk_chunk(json!({"content": s}), None));
                }
                t.content.push_str(&s);
            }
            Out::Delta(Delta::Reasoning(s)) => {
                if let Some(tx) = sink {
                    let _ = tx.send(mk_chunk(json!({"reasoning_content": s}), None));
                }
                t.reasoning.push_str(&s);
            }
            Out::Delta(Delta::ToolCall { id, name, arguments, .. }) => {
                if let Some(tx) = sink {
                    if !hide_server_calls(&name) {
                        let _ = tx.send(mk_chunk(
                            json!({"tool_calls": [{"index": sent_calls, "id": id, "type": "function", "function": {"name": name, "arguments": arguments}}]}),
                            None,
                        ));
                        sent_calls += 1;
                    }
                }
                t.calls.push((id, name, arguments));
            }
            Out::Logprob { token, logprob, top } => {
                t.logprobs.push(json!({"token": token, "logprob": logprob, "bytes": token.as_bytes(),
                    "top_logprobs": top.iter().map(|(tk, l)| json!({"token": tk, "logprob": l, "bytes": tk.as_bytes()})).collect::<Vec<_>>()}));
            }
            Out::Done(u, r) => {
                t.usage = u;
                t.finish = r;
            }
            Out::Error(e) => return Err(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "engine_error", e)),
        }
    }
    Ok(t)
}

async fn exec_server_call(server: &ServerTools, name: &str, args: &str, st: &AppState) -> String {
    let args: Value = serde_json::from_str(args).unwrap_or(json!({}));
    let Some(inv) = &server.invoker else { return "error: no tool executor".into() };
    #[cfg(feature = "ptc")]
    if name == RUN_CODE {
        let code = args.get("code").and_then(Value::as_str).unwrap_or_default();
        let limits = tllm_tools::PtcLimits {
            timeout_ms: st.config.ptc.timeout_ms,
            max_tool_calls: st.config.ptc.max_tool_calls as usize,
            max_output_bytes: st.config.ptc.max_output_kb as usize * 1024,
            ..Default::default()
        };
        let r = tllm_tools::run_script(code, inv.clone(), limits).await;
        return serde_json::to_string(&json!({"result": r.result, "logs": r.logs, "error": r.error}))
            .unwrap_or_default();
    }
    let _ = st;
    match inv.call(name, args).await {
        Ok(o) if o.is_error => format!("error: {}", o.content),
        Ok(o) => o.content,
        Err(e) => format!("error: {e}"),
    }
}

pub async fn chat_completions(
    State(st): State<Arc<AppState>>,
    Extension(tenant): Extension<Tenant>,
    Json(req): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    let model = st.model(req.model.as_deref())?;
    if model.kind == ModelKind::Embedding {
        return Err(ApiError::wrong_endpoint(format!("{} is an embedding model; use /v1/embeddings", model.name)));
    }
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    let n = req.n.unwrap_or(1);
    if n != 1 {
        return Err(ApiError::bad_request(
            "n > 1 is not supported yet; send parallel requests (they batch on the GPU)",
        ));
    }
    let params = sampling(&req)?;
    let stop = req.stop.map(StopField::into_vec).unwrap_or_default();
    let tool_none = req.tool_choice.as_ref().and_then(Value::as_str) == Some("none");
    let (client_tools, server) = split_tools(&st, if tool_none { None } else { req.tools })?;
    let tools = template_tools(&client_tools, &server);
    let mut extra = req.chat_template_kwargs.unwrap_or_default();
    if let Some(rf) = req.response_format {
        extra.insert("response_format".into(), rf);
    }
    let cap = st.config.limits.max_tokens_cap as usize;
    let want = req.max_completion_tokens.or(req.max_tokens).map(|v| v as usize).unwrap_or(cap);
    let mut messages = req.messages;
    // Multimodal: `image_url` content parts are parsed (and data-URIs decoded) here. Running
    // the gemma4v vision tower and splicing its soft tokens happens in the GPU backend
    // (tllm_cuda::gemma_vision + GemmaBackend::prefill_logits_multimodal); that wiring from
    // this HTTP path through the engine is not yet connected, so an image request is refused
    // with a clear message rather than silently dropping the image. Text-only requests skip
    // this entirely and stay on the existing fast path.
    if crate::vision::request_has_images(&messages) {
        return Err(ApiError::bad_request(
            "image input (image_url) is parsed but multimodal inference is not yet wired through \
             this server path; see docs/GEMMA4_VISION.md",
        ));
    }
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = now();
    let model_name = model.name.clone();
    let opts = RenderOptions {
        add_generation_prompt: true,
        tools: tools.clone(),
        reasoning_effort: req.reasoning_effort,
        extra,
    };
    let want_logprobs = req.logprobs == Some(true);
    let server = Arc::new(server);

    let mk_chunk = {
        let (id, model_name) = (id.clone(), model_name.clone());
        move |delta: Value, finish: Option<&str>| {
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": null}]})
        }
    };

    if req.stream {
        let include_usage = req.stream_options.map(|o| o.include_usage).unwrap_or(false);
        let (tx, rx) = mpsc::unbounded_channel::<Value>();
        let st2 = st.clone();
        tokio::spawn(async move {
            let _ = tx.send(mk_chunk(json!({"role": "assistant", "content": ""}), None));
            let mut total = Usage::default();
            let mut finish = "stop";
            for _round in 0..MAX_TOOL_ROUNDS {
                let prompt = match build_prompt(&model, &Value::Array(messages.clone()), &opts) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = tx.send(json!({"error": {"message": e.message}}));
                        return;
                    }
                };
                let max_tokens = want.min(cap).min(model.max_context.saturating_sub(prompt.len()));
                let spec = GenSpec {
                    tenant: tenant.0.clone(),
                    prompt,
                    params: params.clone(),
                    max_tokens,
                    stop: stop.clone(),
                    tools: opts.tools.clone(),
                    raw: false,
                };
                let srv = server.clone();
                let turn = match run_turn(&model, spec, Some(&tx), &mk_chunk, &|n| srv.handles(n)).await {
                    Ok(t) => t,
                    Err(e) => {
                        let _ = tx.send(json!({"error": {"message": e.message, "code": e.code}}));
                        return;
                    }
                };
                add_usage(&mut total, &turn.usage);
                finish = turn.finish;
                if turn.calls.is_empty() || !turn.calls.iter().all(|c| server.handles(&c.1)) {
                    break;
                }
                append_tool_round(&mut messages, &turn, &server, &st2).await;
                finish = "stop";
            }
            let _ = tx.send(mk_chunk(json!({}), Some(finish)));
            if include_usage {
                let _ = tx.send(json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [], "usage": usage_json(&total)}));
            }
        });
        return Ok(sse(rx).into_response());
    }

    let mut total = Usage::default();
    let mut last = None;
    for _round in 0..MAX_TOOL_ROUNDS {
        let prompt = build_prompt(&model, &Value::Array(messages.clone()), &opts)?;
        let max_tokens = want.min(cap).min(model.max_context.saturating_sub(prompt.len()));
        if max_tokens == 0 {
            return Err(ApiError::bad_request(format!(
                "prompt ({} tokens) fills the model context ({})",
                prompt.len(),
                model.max_context
            )));
        }
        let spec = GenSpec {
            tenant: tenant.0.clone(),
            prompt,
            params: params.clone(),
            max_tokens,
            stop: stop.clone(),
            tools: opts.tools.clone(),
            raw: false,
        };
        let turn = run_turn(&model, spec, None, &mk_chunk, &|_| false).await?;
        add_usage(&mut total, &turn.usage);
        let server_only = !turn.calls.is_empty() && turn.calls.iter().all(|c| server.handles(&c.1));
        if server_only {
            append_tool_round(&mut messages, &turn, &server, &st).await;
            continue;
        }
        last = Some(turn);
        break;
    }
    let t = last
        .ok_or_else(|| ApiError::internal(format!("model kept calling server tools for {MAX_TOOL_ROUNDS} rounds")))?;
    let mut msg = json!({"role": "assistant", "content": if t.content.is_empty() && !t.calls.is_empty() { Value::Null } else { Value::String(t.content.clone()) }});
    if !t.reasoning.is_empty() {
        msg["reasoning_content"] = json!(t.reasoning);
    }
    if !t.calls.is_empty() {
        msg["tool_calls"] = Value::Array(
            t.calls.iter().map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}})).collect(),
        );
    }
    let logprobs = if want_logprobs { json!({"content": t.logprobs}) } else { Value::Null };
    Ok(Json(json!({
        "id": id, "object": "chat.completion", "created": created, "model": model_name,
        "choices": [{"index": 0, "message": msg, "finish_reason": t.finish, "logprobs": logprobs}],
        "usage": usage_json(&total),
    }))
    .into_response())
}

async fn append_tool_round(messages: &mut Vec<Value>, turn: &Turn, server: &ServerTools, st: &AppState) {
    let calls: Vec<Value> = turn
        .calls
        .iter()
        .map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}))
        .collect();
    let mut asst = json!({"role": "assistant", "content": turn.content, "tool_calls": calls});
    if !turn.reasoning.is_empty() {
        asst["reasoning_content"] = json!(turn.reasoning);
    }
    messages.push(asst);
    let results = futures_util::future::join_all(
        turn.calls.iter().map(|(_, name, args)| exec_server_call(server, name, args, st)),
    )
    .await;
    for ((id, name, _), out) in turn.calls.iter().zip(results) {
        messages.push(json!({"role": "tool", "tool_call_id": id, "name": name, "content": out}));
    }
}

fn add_usage(total: &mut Usage, u: &Usage) {
    total.prompt_tokens += u.prompt_tokens;
    total.completion_tokens += u.completion_tokens;
    total.total_tokens += u.total_tokens;
    total.cached_tokens += u.cached_tokens;
}

fn usage_json(u: &Usage) -> Value {
    json!({"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens, "total_tokens": u.total_tokens,
           "prompt_tokens_details": {"cached_tokens": u.cached_tokens}})
}

fn sse(rx: mpsc::UnboundedReceiver<Value>) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    use futures_util::StreamExt;
    let s = tokio_stream::wrappers::UnboundedReceiverStream::new(rx)
        .map(|v| Ok(Event::default().data(v.to_string())))
        .chain(futures_util::stream::once(async { Ok(Event::default().data("[DONE]")) }));
    Sse::new(s).keep_alive(KeepAlive::default())
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum PromptField {
    Text(String),
    Texts(Vec<String>),
    Tokens(Vec<u32>),
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: PromptField,
    #[serde(flatten)]
    pub rest: ChatRequest,
}

pub async fn completions(
    State(st): State<Arc<AppState>>,
    Extension(tenant): Extension<Tenant>,
    Json(req): Json<CompletionRequest>,
) -> Result<Response, ApiError> {
    let model = st.model(req.model.as_deref())?;
    let prompt = match req.prompt {
        PromptField::Text(s) => {
            model.tokenizer.encode(&s, model.tokenizer.add_bos, false).map_err(|e| ApiError::internal(e.to_string()))?
        }
        PromptField::Texts(v) if v.len() == 1 => model
            .tokenizer
            .encode(&v[0], model.tokenizer.add_bos, false)
            .map_err(|e| ApiError::internal(e.to_string()))?,
        PromptField::Texts(_) => {
            return Err(ApiError::bad_request("batched prompts: send one request per prompt (they batch on the GPU)"))
        }
        PromptField::Tokens(t) => t,
    };
    let params = sampling(&req.rest)?;
    let cap = st.config.limits.max_tokens_cap as usize;
    let max_tokens = req
        .rest
        .max_tokens
        .map(|v| v as usize)
        .unwrap_or(256)
        .min(cap)
        .min(model.max_context.saturating_sub(prompt.len()));
    let stop = req.rest.stop.map(StopField::into_vec).unwrap_or_default();
    let id = format!("cmpl-{}", uuid::Uuid::new_v4().simple());
    let created = now();
    let spec = GenSpec { tenant: tenant.0, prompt, params, max_tokens, stop, tools: None, raw: true };
    let mut rx = gen::start(&model, spec);
    if req.rest.stream {
        let (tx, out) = mpsc::unbounded_channel::<Value>();
        let name = model.name.clone();
        tokio::spawn(async move {
            while let Some(o) = rx.recv().await {
                let chunk = |text: &str, fin: Option<&str>| json!({"id": id, "object": "text_completion", "created": created, "model": name, "choices": [{"index": 0, "text": text, "finish_reason": fin, "logprobs": null}]});
                match o {
                    Out::Delta(Delta::Content(s)) => {
                        let _ = tx.send(chunk(&s, None));
                    }
                    Out::Done(_, r) => {
                        let _ = tx.send(chunk("", Some(r)));
                    }
                    Out::Error(e) => {
                        let _ = tx.send(json!({"error": {"message": e}}));
                    }
                    _ => {}
                }
            }
        });
        return Ok(sse(out).into_response());
    }
    let mut text = String::new();
    let mut usage = Usage::default();
    let mut finish = "stop";
    while let Some(o) = rx.recv().await {
        match o {
            Out::Delta(Delta::Content(s)) => text.push_str(&s),
            Out::Done(u, r) => {
                usage = u;
                finish = r;
            }
            Out::Error(e) => return Err(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "engine_error", e)),
            _ => {}
        }
    }
    Ok(Json(json!({"id": id, "object": "text_completion", "created": created, "model": model.name,
                   "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": null}], "usage": usage_json(&usage)}))
    .into_response())
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum EmbedInput {
    One(String),
    Many(Vec<String>),
    Tokens(Vec<u32>),
    ManyTokens(Vec<Vec<u32>>),
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingRequest {
    pub model: Option<String>,
    pub input: EmbedInput,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<usize>,
}

pub async fn embeddings(
    State(st): State<Arc<AppState>>,
    Json(req): Json<EmbeddingRequest>,
) -> Result<Response, ApiError> {
    let model = st.model(req.model.as_deref())?;
    if model.kind != ModelKind::Embedding {
        return Err(ApiError::wrong_endpoint(format!(
            "{} is a chat model; pick an embedding model from /v1/models",
            model.name
        )));
    }
    let enc = |s: &str| {
        model.tokenizer.encode(s, model.tokenizer.add_bos, false).map_err(|e| ApiError::internal(e.to_string()))
    };
    let inputs: Vec<Vec<u32>> = match req.input {
        EmbedInput::One(s) => vec![enc(&s)?],
        EmbedInput::Many(v) => v.iter().map(|s| enc(s)).collect::<Result<_, _>>()?,
        EmbedInput::Tokens(t) => vec![t],
        EmbedInput::ManyTokens(t) => t,
    };
    if inputs.is_empty() || inputs.len() > 2048 {
        return Err(ApiError::bad_request("input must have between 1 and 2048 items"));
    }
    let n_tokens: usize = inputs.iter().map(Vec::len).sum();
    let vecs = model.pick_replica().embed(inputs).await.map_err(|e| ApiError::internal(e.to_string()))?;
    let base64 = req.encoding_format.as_deref() == Some("base64");
    let data: Vec<Value> = vecs
        .into_iter()
        .enumerate()
        .map(|(i, mut v)| {
            if let Some(d) = req.dimensions.filter(|&d| d > 0 && d < v.len()) {
                // Matryoshka truncation, then re-normalize.
                v.truncate(d);
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                v.iter_mut().for_each(|x| *x /= n);
            }
            let emb = if base64 {
                let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                Value::String(b64(&bytes))
            } else {
                json!(v)
            };
            json!({"object": "embedding", "index": i, "embedding": emb})
        })
        .collect();
    Ok(Json(json!({"object": "list", "data": data, "model": model.name, "usage": {"prompt_tokens": n_tokens, "total_tokens": n_tokens}})).into_response())
}

fn b64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        o.push(T[(n >> 18) as usize & 63] as char);
        o.push(T[(n >> 12) as usize & 63] as char);
        o.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        o.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    o
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64() {
        assert_eq!(super::b64(b"Man"), "TWFu");
        assert_eq!(super::b64(b"Ma"), "TWE=");
        assert_eq!(super::b64(b"M"), "TQ==");
    }
}
