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
use tllm_core::grammar::GrammarConstraint;
use tllm_core::sampler::SamplingParams;
use tllm_core::template::RenderOptions;
use tllm_core::toolparse::Delta;
use tllm_tools::{ToolDef, ToolInvoker};
use tokio::sync::mpsc;

use crate::gen::{self, GenSpec, Out, Usage};
pub use crate::healthz;
use crate::{AppState, ModelRuntime, Tenant, TenantAuth};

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
    pub fn forbidden(code: &'static str, m: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, code, m)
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
    let mut data: Vec<Value> = Vec::new();
    for m in st.models.values() {
        data.push(model_json(m));
        if m.arch.is_looped() {
            // Routing aliases: the same loaded model with K preset (`<model>:k2`).
            for k in 1..=4u32 {
                let mut v = model_json(m);
                v["id"] = json!(format!("{}:k{k}", m.name));
                v["tuerillm"]["loops"] = json!(k);
                v["tuerillm"]["alias_of"] = json!(m.name);
                data.push(v);
            }
        }
    }
    Json(json!({"object": "list", "data": data}))
}

pub async fn get_model(State(st): State<Arc<AppState>>, Path(id): Path<String>) -> Result<Json<Value>, ApiError> {
    let (m, k) = st.model_routed(Some(&id))?;
    let mut v = model_json(&m);
    if let Some(k) = k {
        v["id"] = json!(id);
        v["tuerillm"]["loops"] = json!(k);
        v["tuerillm"]["alias_of"] = json!(m.name);
    }
    Ok(Json(v))
}

fn model_json(m: &ModelRuntime) -> Value {
    json!({"id": m.name, "object": "model", "created": m.created, "owned_by": "tuerillm",
           "tuerillm": {"arch": m.arch.name(), "kind": m.kind.as_str(),
                        "max_context": m.max_context, "replicas": m.replicas.len(), "source": m.source,
                        "looped": m.arch.is_looped()}})
}

pub async fn version() -> Json<Value> {
    Json(json!({"version": env!("CARGO_PKG_VERSION"), "engine": "tuerillm"}))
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
                    json!({
                        "running": r.stats.running.load(Relaxed),
                        "waiting": r.stats.waiting.load(Relaxed),
                        "kv_usage": r.stats.kv_usage_permille.load(Relaxed) as f64 / 1000.0,
                        "prompt_tokens": r.stats.prompt_tokens.load(Relaxed),
                        "generated_tokens": r.stats.generated_tokens.load(Relaxed),
                        "cached_prompt_tokens": r.stats.cached_prompt_tokens.load(Relaxed),
                        "preemptions": r.stats.preemptions.load(Relaxed),
                        "steps": r.stats.steps.load(Relaxed),
                        "async_steps": r.stats.async_steps.load(Relaxed),
                        "async_overlapped_steps": r.stats.overlap_steps.load(Relaxed),
                    })
                })
                .collect();
            json!({"name": m.name, "arch": m.arch.name(), "kind": m.kind.as_str(), "max_context": m.max_context, "replicas": reps})
        })
        .collect();
    let mcp: Vec<String> = st.mcp.as_ref().map(|h| h.servers()).unwrap_or_default();
    Json(json!({"version": env!("CARGO_PKG_VERSION"), "uptime_secs": st.started.elapsed().as_secs(),
                "ready": st.ready.load(Relaxed), "models": models, "mcp_servers": mcp,
                "engine": tllm_core::engine::engine_reports()}))
}

/// Admin-only graceful unload & shutdown endpoint (`POST /v1/tuerillm/shutdown`), used by
/// TueriDev to immediately release VRAM/RAM when switching providers or closing.
pub async fn shutdown(
    State(st): State<Arc<AppState>>,
    Extension(auth): Extension<TenantAuth>,
) -> Result<Json<Value>, ApiError> {
    if auth.role != "admin" {
        return Err(ApiError::forbidden(
            "admin_required",
            "shutdown requires an admin JWT or API key with role = \"admin\"",
        ));
    }
    st.ready.store(false, std::sync::atomic::Ordering::SeqCst);
    let _ = st.shutdown_tx.send(true);
    Ok(Json(json!({ "shutting_down": true })))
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
    pub ignore_eos: Option<bool>,
    pub n: Option<u32>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<u32>,
    /// Recurrent loop count for looped models (Dory2.0), `1..=4`; the server default otherwise.
    pub loops: Option<u32>,
    /// vLLM `extra_body` form: `{"num_loops": K}` (lower priority than `loops`).
    pub vllm_xargs: Option<Map<String, Value>>,
    pub logit_bias: Option<HashMap<String, f32>>,
    pub response_format: Option<Value>,
    pub reasoning_effort: Option<String>,
    pub chat_template_kwargs: Option<Map<String, Value>>,
    pub user: Option<String>,
    pub parallel_tool_calls: Option<bool>,
    /// OpenAI Omni output modalities, e.g. `["text", "audio"]`.
    pub modalities: Option<Vec<String>>,
    /// OpenAI Omni audio output options, e.g. `{"voice": "alloy", "format": "wav"}`.
    pub audio: Option<Value>,
}

/// Shared generation request parameters across `/v1/chat/completions` and `/v1/completions`.
pub type GenCommon = ChatRequest;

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
    if let Some(l) = r.loops {
        if !(1..=4).contains(&l) {
            return Err(ApiError::bad_request("loops must be between 1 and 4"));
        }
        p.loops = Some(l);
    }
    p.logprobs = r.logprobs.unwrap_or(false) || r.top_logprobs.unwrap_or(0) > 0;
    if p.logprobs {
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
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    let (model, alias_loops) = st.model_routed(req.model.as_deref())?;
    if !auth.can_use_model(&model.name) {
        return Err(ApiError::forbidden(
            "model_access_denied",
            format!("API key is not authorized for model {:?}", model.name),
        ));
    }
    if !model.kind.is_chat_compatible() {
        return Err(ApiError::wrong_endpoint(format!(
            "{} is a {} model; use its modality endpoint (e.g. /v1/embeddings, /v1/rerank, /v1/audio/*, /v1/videos/*)",
            model.name,
            model.kind.as_str()
        )));
    }
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    let n = req.n.unwrap_or(1);
    if n == 0 || n > 16 {
        return Err(ApiError::bad_request("n must be between 1 and 16"));
    }
    if req.stream && n > 1 {
        return Err(ApiError::bad_request(
            "n > 1 with stream=true is not supported; use stream=false or parallel requests",
        ));
    }
    let loops = resolve_loops_routed(req.loops, req.vllm_xargs.as_ref(), alias_loops, st.default_loops)?;
    let report_loops = effective_loops(&model, loops);
    let params = sampling(&req)?;
    let ignore_eos = req.ignore_eos.unwrap_or(false);
    let stop = req.stop.map(StopField::into_vec).unwrap_or_default();
    let tool_none = req.tool_choice.as_ref().and_then(Value::as_str) == Some("none");
    let has_mcp_req =
        req.tools.as_ref().is_some_and(|ts| ts.iter().any(|t| t.get("type").and_then(Value::as_str) == Some("mcp")));
    if has_mcp_req && !auth.allow_mcp {
        return Err(ApiError::forbidden("mcp_access_denied", "API key is not permitted to invoke server MCP tools"));
    }
    let (client_tools, server) = split_tools(&st, if tool_none { None } else { req.tools })?;
    let tools = template_tools(&client_tools, &server);
    let grammar = match &req.response_format {
        Some(rf) => GrammarConstraint::from_response_format(rf).map_err(|e| ApiError::bad_request(e.to_string()))?,
        None => None,
    };
    let mut extra = req.chat_template_kwargs.unwrap_or_default();
    if let Some(rf) = req.response_format {
        extra.insert("response_format".into(), rf);
    }
    let cap = st.config.limits.max_tokens_cap as usize;
    let want = req.max_completion_tokens.or(req.max_tokens).map(|v| v as usize).unwrap_or(cap);
    let mut messages = req.messages;
    let want_audio_out = req.modalities.as_ref().is_some_and(|ms| ms.iter().any(|m| m.eq_ignore_ascii_case("audio")))
        || req.audio.is_some();
    let audio_voice =
        req.audio.as_ref().and_then(|a| a.get("voice")).and_then(Value::as_str).unwrap_or("alloy").to_string();
    let audio_fmt =
        req.audio.as_ref().and_then(|a| a.get("format")).and_then(Value::as_str).unwrap_or("wav").to_string();

    // Decode multimodal `input_audio` clips (Omni / Whisper-in-Chat) and splice transcripts into user context!
    for m in &mut messages {
        if let Some(c) = m.get("content").cloned() {
            let parsed = crate::vision::parse_content(&c);
            if !parsed.audios.is_empty() {
                let mut parts_txt = Vec::new();
                for wav_bytes in &parsed.audios {
                    let ab = tllm_core::media::decode_wav_mono_f32(wav_bytes)
                        .map_err(|e| ApiError::bad_request(format!("input_audio WAV decode failed: {e}")))?;
                    let pcm_16k = tllm_core::media::resample_mono(&ab.samples_mono, ab.sample_rate, 16_000);
                    let tr = model
                        .pick_replica()
                        .transcribe_audio(pcm_16k, false, None)
                        .await
                        .map_err(|e| ApiError::internal(format!("input_audio transcription failed: {e}")))?;
                    parts_txt.push(format!("<audio_transcript>{tr}</audio_transcript>"));
                }
                if !parsed.text.is_empty() {
                    parts_txt.push(parsed.text);
                }
                if parsed.images.is_empty() {
                    m["content"] = Value::String(parts_txt.join("\n"));
                }
            }
        }
    }

    // Validate SSRF policy and encode multimodal `image_url` inputs if present.
    let mut initial_embed_overrides: Vec<(usize, Arc<Vec<f32>>)> = Vec::new();
    let mut vision_soft_groups: Vec<Vec<Arc<Vec<f32>>>> = Vec::new();
    for m in &messages {
        if let Some(c) = m.get("content") {
            let parsed = crate::vision::parse_content(c);
            for img in parsed.images {
                let raw = crate::vision::resolve_image_bytes(&img, st.config.security.allow_private_image_urls)
                    .await
                    .map_err(|e| {
                    if e.contains("SSRF") {
                        ApiError::forbidden("ssrf_blocked", e)
                    } else {
                        ApiError::bad_request(e)
                    }
                })?;
                let (iw, ih, rgb) = crate::vision::decode_image_rgb(&raw).map_err(ApiError::bad_request)?;
                let encoded = model
                    .pick_replica()
                    .encode_image(iw, ih, rgb)
                    .await
                    .map_err(|e| ApiError::internal(format!("vision encode failed: {e}")))?;
                let Some((n_soft, flat)) = encoded else {
                    return Err(ApiError::bad_request(format!(
                        "model {:?} does not have a multimodal vision projector (mmproj) loaded",
                        model.name
                    )));
                };
                if n_soft == 0 || flat.len() % n_soft != 0 {
                    return Err(ApiError::internal("vision tower returned invalid soft-token buffer"));
                }
                let dim = flat.len() / n_soft;
                let group: Vec<Arc<Vec<f32>>> =
                    (0..n_soft).map(|si| Arc::new(flat[si * dim..(si + 1) * dim].to_vec())).collect();
                vision_soft_groups.push(group);
            }
        }
    }
    let has_vision_groups = !vision_soft_groups.is_empty();
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = now();
    let model_name = model.name.clone();
    let opts = RenderOptions {
        add_generation_prompt: true,
        tools: tools.clone(),
        reasoning_effort: req.reasoning_effort,
        extra,
    };
    if has_vision_groups {
        // Splice `n_soft` image placeholder tokens per image into the user messages & record offsets!
        // Gemma 4 uses `<|image|>` wrapped in `<|image>...<image|>`; Gemma 3 uses `<image_soft_token>`
        // wrapped in `<start_of_image>...<end_of_image>`; Mistral/Pixtral uses `[IMG]...[IMG_END]`.
        let soft_tok_str = ["<|image|>", "<image_soft_token>", "[IMG]", "<|image_pad|>", "<image>"]
            .into_iter()
            .find(|&s| model.tokenizer.token_id(s).is_some());
        let mut group_iter = vision_soft_groups.iter();
        for m in &mut messages {
            if let Some(c) = m.get("content").cloned() {
                let parsed = crate::vision::parse_content(&c);
                if !parsed.images.is_empty() {
                    let mut expanded = String::new();
                    for _ in &parsed.images {
                        if let Some(grp) = group_iter.next() {
                            if let Some(st_lit) = soft_tok_str {
                                if st_lit == "<|image|>" && model.tokenizer.token_id("<|image>").is_some() {
                                    expanded.push_str("<|image>");
                                } else if model.tokenizer.token_id("<start_of_image>").is_some() {
                                    expanded.push_str("<start_of_image>");
                                }
                                for _ in 0..grp.len() {
                                    expanded.push_str(st_lit);
                                }
                                if st_lit == "<|image|>" && model.tokenizer.token_id("<image|>").is_some() {
                                    expanded.push_str("<image|>");
                                } else if model.tokenizer.token_id("<end_of_image>").is_some() {
                                    expanded.push_str("<end_of_image>");
                                } else if st_lit == "[IMG]" && model.tokenizer.token_id("[IMG_END]").is_some() {
                                    expanded.push_str("[IMG_END]");
                                }
                            }
                        }
                    }
                    expanded.push_str(&parsed.text);
                    m["content"] = Value::String(expanded);
                }
            }
        }
        let base_prompt = build_prompt(&model, &Value::Array(messages.clone()), &opts)?;
        if let Some(st_id) = soft_tok_str.and_then(|s| model.tokenizer.token_id(s)) {
            let mut flat_all = vision_soft_groups.into_iter().flatten();
            for (pos, &tid) in base_prompt.iter().enumerate() {
                if tid == st_id {
                    if let Some(vec_arc) = flat_all.next() {
                        initial_embed_overrides.push((pos, vec_arc));
                    }
                }
            }
        } else {
            // Byte/mock tokenizer without a dedicated `<image_soft_token>` symbol: prepend soft-token slots!
            let flat_all: Vec<Arc<Vec<f32>>> = vision_soft_groups.into_iter().flatten().collect();
            for (pos, v) in flat_all.into_iter().enumerate() {
                initial_embed_overrides.push((pos, v));
            }
        }
    }
    let want_logprobs = params.logprobs;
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
            for round in 0..MAX_TOOL_ROUNDS {
                let mut prompt = match build_prompt(&model, &Value::Array(messages.clone()), &opts) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = tx.send(json!({"error": {"message": e.message}}));
                        return;
                    }
                };
                if round == 0 && !initial_embed_overrides.is_empty() && prompt.len() < initial_embed_overrides.len() {
                    let mut pad = vec![0u32; initial_embed_overrides.len()];
                    pad.append(&mut prompt);
                    prompt = pad;
                }
                let max_tokens = want.min(cap).min(model.max_context.saturating_sub(prompt.len()));
                let spec = GenSpec {
                    tenant: tenant.0.clone(),
                    prompt,
                    params: params.clone(),
                    max_tokens,
                    stop: stop.clone(),
                    ignore_eos,
                    tools: opts.tools.clone(),
                    grammar: grammar.clone(),
                    embed_overrides: if round == 0 { initial_embed_overrides.clone() } else { vec![] },
                    loops,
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
                st2.record_tokens(&tenant.0, turn.usage.total_tokens as u64);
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
                let _ = tx.send(json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [], "usage": usage_json(&total, report_loops)}));
            }
        });
        return Ok(with_loops_header(sse(rx).into_response(), report_loops));
    }

    if n > 1 {
        let prompt = build_prompt(&model, &Value::Array(messages.clone()), &opts)?;
        let max_tokens = want.min(cap).min(model.max_context.saturating_sub(prompt.len()));
        if max_tokens == 0 {
            return Err(ApiError::bad_request("prompt fills the model context"));
        }
        let futs = (0..n).map(|idx| {
            let mut p = params.clone();
            p.seed = p.seed.map(|s| s.wrapping_add(idx as u64));
            let spec = GenSpec {
                tenant: tenant.0.clone(),
                prompt: prompt.clone(),
                params: p,
                max_tokens,
                stop: stop.clone(),
                ignore_eos,
                tools: opts.tools.clone(),
                grammar: grammar.clone(),
                embed_overrides: initial_embed_overrides.clone(),
                loops,
                raw: false,
            };
            run_turn(&model, spec, None, &mk_chunk, &|_| false)
        });
        let turns = futures_util::future::try_join_all(futs).await?;
        let mut total = Usage::default();
        let mut choices = Vec::with_capacity(turns.len());
        for (idx, t) in turns.into_iter().enumerate() {
            st.record_tokens(&tenant.0, t.usage.total_tokens as u64);
            add_usage(&mut total, &t.usage);
            let mut msg = json!({"role": "assistant", "content": if t.content.is_empty() && !t.calls.is_empty() { Value::Null } else { Value::String(t.content) }});
            if !t.reasoning.is_empty() {
                msg["reasoning_content"] = json!(t.reasoning);
            }
            if !t.calls.is_empty() {
                msg["tool_calls"] = Value::Array(
                    t.calls.iter().map(|(cid, name, args)| json!({"id": cid, "type": "function", "function": {"name": name, "arguments": args}})).collect(),
                );
            }
            let lp = if want_logprobs { json!({"content": t.logprobs}) } else { Value::Null };
            choices.push(json!({"index": idx, "message": msg, "finish_reason": t.finish, "logprobs": lp}));
        }
        return Ok(Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": model_name,
            "choices": choices, "usage": usage_json(&total, report_loops),
        }))
        .into_response()
        .pipe_loops(report_loops));
    }

    let mut total = Usage::default();
    let mut last = None;
    for round in 0..MAX_TOOL_ROUNDS {
        let mut prompt = build_prompt(&model, &Value::Array(messages.clone()), &opts)?;
        if round == 0 && !initial_embed_overrides.is_empty() && prompt.len() < initial_embed_overrides.len() {
            let mut pad = vec![0u32; initial_embed_overrides.len()];
            pad.append(&mut prompt);
            prompt = pad;
        }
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
            ignore_eos,
            tools: opts.tools.clone(),
            grammar: grammar.clone(),
            embed_overrides: if round == 0 { initial_embed_overrides.clone() } else { vec![] },
            loops,
            raw: false,
        };
        let turn = run_turn(&model, spec, None, &mk_chunk, &|_| false).await?;
        st.record_tokens(&tenant.0, turn.usage.total_tokens as u64);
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
    if want_audio_out && !t.content.is_empty() {
        let (sr, mono) = model
            .pick_replica()
            .synthesize_speech(t.content.clone(), audio_voice, 1.0)
            .await
            .map_err(|e| ApiError::internal(format!("Omni audio synthesis failed: {e}")))?;
        let audio_bytes = if audio_fmt == "pcm" || audio_fmt == "pcm16" {
            tllm_core::media::encode_pcm_s16le(&mono)
        } else {
            tllm_core::media::encode_wav_pcm16(sr, 1, &mono)
        };
        msg["audio"] = json!({
            "id": format!("audio_{}", uuid::Uuid::new_v4().simple()),
            "data": crate::vision::base64_encode(&audio_bytes),
            "expires_at": created + 3600,
            "transcript": t.content,
        });
    }
    let logprobs = if want_logprobs { json!({"content": t.logprobs}) } else { Value::Null };
    Ok(Json(json!({
        "id": id, "object": "chat.completion", "created": created, "model": model_name,
        "choices": [{"index": 0, "message": msg, "finish_reason": t.finish, "logprobs": logprobs}],
        "usage": usage_json(&total, report_loops),
    }))
    .into_response()
    .pipe_loops(report_loops))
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

fn usage_json(u: &Usage, loops: Option<u32>) -> Value {
    let mut v = json!({"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens, "total_tokens": u.total_tokens,
           "prompt_tokens_details": {"cached_tokens": u.cached_tokens}});
    if let Some(k) = loops {
        v["loops"] = json!(k);
    }
    v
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
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<CompletionRequest>,
) -> Result<Response, ApiError> {
    let (model, alias_loops) = st.model_routed(req.model.as_deref())?;
    if !auth.can_use_model(&model.name) {
        return Err(ApiError::forbidden(
            "model_access_denied",
            format!("API key is not authorized for model {:?}", model.name),
        ));
    }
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
    let grammar = match &req.rest.response_format {
        Some(rf) => GrammarConstraint::from_response_format(rf).map_err(|e| ApiError::bad_request(e.to_string()))?,
        None => None,
    };
    let loops = resolve_loops_routed(req.rest.loops, req.rest.vllm_xargs.as_ref(), alias_loops, st.default_loops)?;
    let report_loops = effective_loops(&model, loops);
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
    let ignore_eos = req.rest.ignore_eos.unwrap_or(false);
    let id = format!("cmpl-{}", uuid::Uuid::new_v4().simple());
    let created = now();
    let spec = GenSpec {
        tenant: tenant.0.clone(),
        prompt,
        params,
        max_tokens,
        stop,
        ignore_eos,
        tools: None,
        grammar,
        embed_overrides: vec![],
        loops,
        raw: true,
    };
    let mut rx = gen::start(&model, spec);
    if req.rest.stream {
        let include_usage = req.rest.stream_options.map(|o| o.include_usage).unwrap_or(false);
        let (tx, out) = mpsc::unbounded_channel::<Value>();
        let name = model.name.clone();
        let st2 = st.clone();
        let tname = tenant.0.clone();
        tokio::spawn(async move {
            while let Some(o) = rx.recv().await {
                let chunk = |text: &str, fin: Option<&str>| json!({"id": id, "object": "text_completion", "created": created, "model": name, "choices": [{"index": 0, "text": text, "finish_reason": fin, "logprobs": null}]});
                match o {
                    Out::Delta(Delta::Content(s)) => {
                        let _ = tx.send(chunk(&s, None));
                    }
                    Out::Done(u, r) => {
                        st2.record_tokens(&tname, u.total_tokens as u64);
                        let _ = tx.send(chunk("", Some(r)));
                        if include_usage {
                            let _ = tx.send(json!({"id": id, "object": "text_completion", "created": created, "model": name, "choices": [], "usage": usage_json(&u, report_loops)}));
                        }
                    }
                    Out::Error(e) => {
                        let _ = tx.send(json!({"error": {"message": e}}));
                    }
                    _ => {}
                }
            }
        });
        return Ok(with_loops_header(sse(out).into_response(), report_loops));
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
    st.record_tokens(&tenant.0, usage.total_tokens as u64);
    Ok(Json(json!({"id": id, "object": "text_completion", "created": created, "model": model.name,
                   "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": null}], "usage": usage_json(&usage, report_loops)}))
    .into_response()
    .pipe_loops(report_loops))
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
    Extension(tenant): Extension<Tenant>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<EmbeddingRequest>,
) -> Result<Response, ApiError> {
    let model = st.model(req.model.as_deref())?;
    if !auth.can_use_model(&model.name) {
        return Err(ApiError::forbidden(
            "model_access_denied",
            format!("API key is not authorized for model {:?}", model.name),
        ));
    }
    if !model.kind.is_bert_family() {
        return Err(ApiError::wrong_endpoint(format!(
            "{} is a {} model; pick an embedding/BERT model from /v1/models",
            model.name,
            model.kind.as_str()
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
    st.record_tokens(&tenant.0, n_tokens as u64);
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

// --- vLLM & OpenAI Responses compatibility endpoints ---------------------------------

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct TokenizeRequest {
    pub model: Option<String>,
    pub prompt: Option<String>,
    pub messages: Option<Vec<Value>>,
    pub add_special_tokens: Option<bool>,
}

/// vLLM-compatible `/v1/tokenize` (and `/tokenize`) endpoint.
pub async fn tokenize(
    State(st): State<Arc<AppState>>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<TokenizeRequest>,
) -> Result<Json<Value>, ApiError> {
    let model = st.model(req.model.as_deref())?;
    if !auth.can_use_model(&model.name) {
        return Err(ApiError::forbidden("model_access_denied", "API key not authorized for model"));
    }
    let tokens = if let Some(msgs) = req.messages {
        build_prompt(&model, &Value::Array(msgs), &RenderOptions { add_generation_prompt: true, ..Default::default() })?
    } else if let Some(p) = req.prompt {
        let add_bos = req.add_special_tokens.unwrap_or(model.tokenizer.add_bos);
        model.tokenizer.encode(&p, add_bos, false).map_err(|e| ApiError::internal(e.to_string()))?
    } else {
        return Err(ApiError::bad_request("tokenize requires either `prompt` or `messages`"));
    };
    Ok(Json(json!({
        "count": tokens.len(),
        "max_model_len": model.max_context,
        "tokens": tokens,
    })))
}

#[derive(Debug, Deserialize)]
pub struct DetokenizeRequest {
    pub model: Option<String>,
    pub tokens: Vec<u32>,
}

/// vLLM-compatible `/v1/detokenize` (and `/detokenize`) endpoint.
pub async fn detokenize(
    State(st): State<Arc<AppState>>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<DetokenizeRequest>,
) -> Result<Json<Value>, ApiError> {
    let model = st.model(req.model.as_deref())?;
    if !auth.can_use_model(&model.name) {
        return Err(ApiError::forbidden("model_access_denied", "API key not authorized for model"));
    }
    let prompt = model.tokenizer.decode(&req.tokens, false);
    Ok(Json(json!({ "prompt": prompt })))
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct ResponsesRequest {
    pub model: Option<String>,
    pub input: Value,
    pub instructions: Option<String>,
    pub max_output_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub ignore_eos: Option<bool>,
    pub text: Option<Value>,
    /// Recurrent loop count for looped models (integer 1..=4); omitted = server default.
    pub loops: Option<u32>,
    /// vLLM `extra_body` form: `{"num_loops": K}` (lower priority than `loops`).
    pub vllm_xargs: Option<Map<String, Value>>,
}

/// Validate a request's `loops` (1..=4) and apply the server default when absent.
/// `None` result means the backend picks its model default.
pub(crate) fn resolve_loops(req: Option<u32>, server_default: Option<u32>) -> Result<Option<u32>, ApiError> {
    if let Some(l) = req {
        if !(1..=4).contains(&l) {
            return Err(ApiError::bad_request("loops must be between 1 and 4"));
        }
    }
    Ok(req.or(server_default))
}

/// Parse vLLM's `vllm_xargs.num_loops` (integer, or a numeric string as vLLM's xargs allow).
fn xargs_loops(x: Option<&Map<String, Value>>) -> Result<Option<u32>, ApiError> {
    let Some(v) = x.and_then(|m| m.get("num_loops")) else { return Ok(None) };
    let k = match v {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => s.trim().parse::<u64>().ok(),
        _ => None,
    };
    match k {
        Some(k) if (1..=4).contains(&k) => Ok(Some(k as u32)),
        _ => Err(ApiError::bad_request("vllm_xargs.num_loops must be an integer between 1 and 4")),
    }
}

/// Effective K for a request, in priority order: the `loops` field, `vllm_xargs.num_loops`, the model-name
/// alias (`<model>:k2`), the server default. `None` = the backend's model default.
pub(crate) fn resolve_loops_routed(
    req: Option<u32>,
    xargs: Option<&Map<String, Value>>,
    alias: Option<u32>,
    server_default: Option<u32>,
) -> Result<Option<u32>, ApiError> {
    let x = xargs_loops(xargs)?;
    resolve_loops(req.or(x).or(alias), server_default)
}

/// K reported to the client: only for looped models; falls back to the model's full depth (4).
pub(crate) fn effective_loops(model: &ModelRuntime, loops: Option<u32>) -> Option<u32> {
    model.arch.is_looped().then(|| loops.unwrap_or(4))
}

/// Attach `x-tuerillm-loops` to a response for looped models.
fn with_loops_header(mut resp: Response, loops: Option<u32>) -> Response {
    if let Some(k) = loops {
        resp.headers_mut().insert("x-tuerillm-loops", axum::http::HeaderValue::from(k));
    }
    resp
}

trait PipeLoops {
    fn pipe_loops(self, loops: Option<u32>) -> Response;
}

impl PipeLoops for Response {
    fn pipe_loops(self, loops: Option<u32>) -> Response {
        with_loops_header(self, loops)
    }
}

/// OpenAI `/v1/responses` compatibility endpoint.
pub async fn responses(
    State(st): State<Arc<AppState>>,
    Extension(tenant): Extension<Tenant>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<ResponsesRequest>,
) -> Result<Response, ApiError> {
    let (model, alias_loops) = st.model_routed(req.model.as_deref())?;
    if !auth.can_use_model(&model.name) {
        return Err(ApiError::forbidden("model_access_denied", "API key not authorized for model"));
    }
    if !model.kind.is_chat_compatible() {
        return Err(ApiError::wrong_endpoint(format!(
            "{} is a {} model; use its modality endpoint",
            model.name,
            model.kind.as_str()
        )));
    }
    let mut messages = Vec::new();
    if let Some(sys) = req.instructions.filter(|s| !s.is_empty()) {
        messages.push(json!({"role": "system", "content": sys}));
    }
    match req.input {
        Value::String(s) => messages.push(json!({"role": "user", "content": s})),
        Value::Array(arr) => messages.extend(arr),
        _ => return Err(ApiError::bad_request("input must be a string or message array")),
    }
    let response_format = req.text.and_then(|t| t.get("format").cloned());
    let grammar = match &response_format {
        Some(rf) => GrammarConstraint::from_response_format(rf).map_err(|e| ApiError::bad_request(e.to_string()))?,
        None => None,
    };
    let chat_like =
        ChatRequest { model: req.model.clone(), temperature: req.temperature, top_p: req.top_p, ..Default::default() };
    let loops = resolve_loops_routed(req.loops, req.vllm_xargs.as_ref(), alias_loops, st.default_loops)?;
    let report_loops = effective_loops(&model, loops);
    let params = sampling(&chat_like)?;
    let opts = RenderOptions { add_generation_prompt: true, ..Default::default() };
    let prompt = build_prompt(&model, &Value::Array(messages), &opts)?;
    let cap = st.config.limits.max_tokens_cap as usize;
    let want = req.max_output_tokens.map(|x| x as usize).unwrap_or(cap);
    let max_tokens = want.min(cap).min(model.max_context.saturating_sub(prompt.len()));
    let spec = GenSpec {
        tenant: tenant.0.clone(),
        prompt,
        params,
        max_tokens,
        stop: vec![],
        ignore_eos: req.ignore_eos.unwrap_or(false),
        tools: None,
        grammar,
        embed_overrides: vec![],
        loops,
        raw: false,
    };
    let dummy_chunk = |_: Value, _: Option<&str>| Value::Null;
    let t = run_turn(&model, spec, None, &dummy_chunk, &|_| false).await?;
    st.record_tokens(&tenant.0, t.usage.total_tokens as u64);
    let rid = format!("resp_{}", uuid::Uuid::new_v4().simple());
    Ok(Json(json!({
        "id": rid,
        "object": "response",
        "created_at": now(),
        "status": "completed",
        "model": model.name,
        "output_text": t.content,
        "output": [{
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": t.content, "annotations": []}]
        }],
        "usage": {
            "input_tokens": t.usage.prompt_tokens,
            "output_tokens": t.usage.completion_tokens,
            "total_tokens": t.usage.total_tokens,
            "loops": report_loops,
        }
    }))
    .into_response()
    .pipe_loops(report_loops))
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
    use super::*;

    #[test]
    fn loops_parse_and_validate() {
        let none: ChatRequest = serde_json::from_str(r#"{"messages":[]}"#).unwrap();
        assert_eq!(none.loops, None);
        for l in 1..=4u32 {
            let r: ChatRequest = serde_json::from_str(&format!(r#"{{"messages":[],"loops":{l}}}"#)).unwrap();
            assert_eq!(resolve_loops(r.loops, None).unwrap(), Some(l));
        }
        for bad in [0u32, 5] {
            let e = resolve_loops(Some(bad), None).unwrap_err();
            assert_eq!(e.status, StatusCode::BAD_REQUEST);
            // The server default is not consulted for an invalid request value.
            assert!(resolve_loops(Some(bad), Some(2)).is_err());
        }
        let c: CompletionRequest = serde_json::from_str(r#"{"prompt":"hi","loops":3}"#).unwrap();
        assert_eq!(c.rest.loops, Some(3));
        let r: ResponsesRequest = serde_json::from_str(r#"{"input":"hi","loops":2}"#).unwrap();
        assert_eq!(r.loops, Some(2));
    }

    #[test]
    fn loops_alias_and_xargs_parse() {
        use crate::parse_loops_alias as p;
        assert_eq!(p("dory:k2"), Some(("dory", 2)));
        assert_eq!(p("dory@k3"), Some(("dory", 3)));
        assert_eq!(p("org/dory-4b@loops=4"), Some(("org/dory-4b", 4)));
        assert_eq!(p("dory:k"), None);
        assert_eq!(p("dory:latest"), None);
        assert_eq!(p("dory"), None);
        let x = |v: Value| v.as_object().cloned();
        let r = |req, xa: Option<Map<String, Value>>, al, d| resolve_loops_routed(req, xa.as_ref(), al, d);
        assert_eq!(r(None, x(json!({"num_loops": 2})), Some(3), Some(4)).unwrap(), Some(2));
        assert_eq!(r(Some(1), x(json!({"num_loops": 2})), Some(3), Some(4)).unwrap(), Some(1));
        assert_eq!(r(None, None, Some(3), Some(4)).unwrap(), Some(3));
        assert_eq!(r(None, x(json!({"other": 1})), None, Some(4)).unwrap(), Some(4));
        assert!(r(None, x(json!({"num_loops": 5})), None, None).is_err());
        assert!(r(None, x(json!({"num_loops": 1.5})), None, None).is_err());
    }

    #[test]
    fn loops_default_and_override() {
        assert_eq!(resolve_loops(None, None).unwrap(), None);
        assert_eq!(resolve_loops(None, Some(3)).unwrap(), Some(3));
        assert_eq!(resolve_loops(Some(1), Some(3)).unwrap(), Some(1));
        assert_eq!(resolve_loops(Some(4), None).unwrap(), Some(4));
    }

    #[test]
    fn base64() {
        assert_eq!(super::b64(b"Man"), "TWFu");
        assert_eq!(super::b64(b"Ma"), "TWE=");
        assert_eq!(super::b64(b"M"), "TQ==");
    }
}
