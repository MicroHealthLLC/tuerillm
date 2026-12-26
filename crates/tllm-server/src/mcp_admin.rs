//! Model Context Protocol (`MCP` JSON-RPC 2.0) Administration & AI-Configuration Server.
//!
//! Makes TueriLLM 100% configurable and operable by AI agents (Claude Desktop, Cursor,
//! Google Antigravity, Windsurf, OpenCode, etc.) over BOTH:
//! - **Stdio** (`tuerillm mcp-serve` — zero network setup, standard newline-delimited JSON-RPC 2.0), and
//! - **Streamable HTTP** (`POST /mcp` on `tllm-server` — open in local no-key mode; requires
//!   `role = "admin"` when API keys are configured).

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use serde_json::{json, Value};
use tllm_core::arch::ModelSpec;
use tllm_core::autotune::{autotune, HostHardware, TuneProfile};
use tllm_core::catalog;
use tllm_core::config::{default_write_path, file_set, hash_api_key, write_atomic, Config, KeyPolicy, ModelEntry};
use tllm_core::gpu::GpuInfo;
use tllm_gguf::Gguf;
use tllm_hub::{Hub, HubConfig, ModelRef};

use crate::api::ApiError;
use crate::{AppState, TenantAuth};

/// Shared context for executing MCP administration tools from either HTTP or stdio.
#[derive(Clone)]
pub struct AdminMcpContext {
    pub config_path: Option<PathBuf>,
    pub gpus: Vec<GpuInfo>,
    pub live_state: Option<Arc<AppState>>,
}

impl AdminMcpContext {
    fn load_cfg(&self) -> Result<(Config, PathBuf)> {
        if let Some(st) = &self.live_state {
            let p = st.config_file.clone().unwrap_or_else(default_write_path);
            if p.exists() {
                if let Ok(loaded) = Config::load(Some(&p)) {
                    return Ok((loaded.config, p));
                }
            }
            return Ok((st.config.clone(), p));
        }
        if let Some(exp) = &self.config_path {
            if !exp.exists() {
                return Ok((Config::default(), exp.clone()));
            }
        }
        let loaded = Config::load(self.config_path.as_deref())?;
        let path = loaded.file.or_else(|| self.config_path.clone()).unwrap_or_else(default_write_path);
        Ok((loaded.config, path))
    }

    fn hub_for(c: &Config) -> Result<Hub> {
        Ok(Hub::new(HubConfig {
            endpoint: c.hub.endpoint.clone(),
            token: c.hf_token(),
            cache_dir: c.cache_dir(),
            allow_low_bit: true,
            concurrency: c.hub.concurrency.max(1) as usize,
        })?)
    }
}

/// Streamable HTTP `POST /mcp` handler for `tllm-server`.
pub async fn http_handler(
    State(st): State<Arc<AppState>>,
    Extension(auth): Extension<TenantAuth>,
    Json(payload): Json<Value>,
) -> Result<Response, ApiError> {
    if auth.role != "admin" {
        return Err(ApiError::forbidden(
            "admin_required",
            "MCP administration requires an API key with role = \"admin\" (or local no-key mode)",
        ));
    }
    let ctx = AdminMcpContext { config_path: st.config_file.clone(), gpus: st.gpus.clone(), live_state: Some(st) };
    match handle_rpc_value(ctx, payload).await {
        Some(resp) => Ok(Json(resp).into_response()),
        None => Ok(StatusCode::ACCEPTED.into_response()),
    }
}

/// Run the MCP administration server over stdin/stdout (`tuerillm mcp-serve`).
pub async fn run_stdio(explicit_cfg: Option<&Path>, gpus: Vec<GpuInfo>) -> Result<()> {
    let ctx = AdminMcpContext { config_path: explicit_cfg.map(Path::to_path_buf), gpus, live_state: None };
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                writeln!(stdout, "{err}")?;
                stdout.flush()?;
                continue;
            }
        };
        if let Some(resp) = handle_rpc_value(ctx.clone(), parsed).await {
            writeln!(stdout, "{}", serde_json::to_string(&resp)?)?;
            stdout.flush()?;
        }
    }
    Ok(())
}

async fn handle_rpc_value(ctx: AdminMcpContext, req: Value) -> Option<Value> {
    if let Some(batch) = req.as_array() {
        let items = batch.clone();
        let mut out = Vec::new();
        for item in items {
            if let Some(r) = handle_single(ctx.clone(), item).await {
                out.push(r);
            }
        }
        return (!out.is_empty()).then_some(Value::Array(out));
    }
    handle_single(ctx, req).await
}

async fn handle_single(ctx: AdminMcpContext, req: Value) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications (no `id`) receive no response per JSON-RPC 2.0 / MCP spec.
    if id.is_none() || method.starts_with("notifications/") {
        return None;
    }
    let id = id.unwrap_or(Value::Null);

    let res: std::result::Result<Value, (i32, String)> = match method {
        "initialize" => {
            let client_ver = params.get("protocolVersion").and_then(Value::as_str).unwrap_or("2025-03-26");
            Ok(json!({
                "protocolVersion": client_ver,
                "capabilities": {
                    "tools": { "listChanged": false },
                    "resources": { "subscribe": false, "listChanged": false }
                },
                "serverInfo": {
                    "name": "tuerillm-admin",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "instructions": "Use tuerillm_* tools to detect GPUs, browse/search/pull GGUF & Safetensors/ONNX models across Chat/Omni/STT/TTS/Music/Video/BERT, run 1-step AutoTune, manage scoped API keys, and configure TueriLLM."
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": mcp_tool_definitions() })),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("").to_string();
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match execute_tool(ctx, name, args).await {
                Ok(val) => Ok(json!({
                    "content": [{
                        "type": "text",
                        "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                    }],
                    "structuredContent": val,
                    "isError": false
                })),
                Err(e) => Ok(json!({
                    "content": [{ "type": "text", "text": format!("error: {e:#}") }],
                    "isError": true
                })),
            }
        }
        "resources/list" => Ok(json!({
            "resources": [
                {
                    "uri": "tuerillm://config",
                    "name": "Active TueriLLM Configuration",
                    "mimeType": "application/toml",
                    "description": "Current merged TueriLLM TOML configuration"
                },
                {
                    "uri": "tuerillm://catalog",
                    "name": "Curated Multimodal Model Catalog",
                    "mimeType": "application/json",
                    "description": "Popular Hugging Face models across Chat, Omni, STT, TTS, Music, Video, and BERT"
                }
            ]
        })),
        "resources/read" => {
            let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
            match uri {
                "tuerillm://config" => match ctx.load_cfg().and_then(|(c, _)| c.to_toml_string()) {
                    Ok(toml_s) => Ok(json!({
                        "contents": [{ "uri": uri, "mimeType": "application/toml", "text": toml_s }]
                    })),
                    Err(e) => Err((-32603, e.to_string())),
                },
                "tuerillm://catalog" => Ok(json!({
                    "contents": [{
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": serde_json::to_string_pretty(catalog::all()).unwrap_or_default()
                    }]
                })),
                _ => Err((-32602, format!("unknown resource URI {uri:?}"))),
            }
        }
        _ => Err((-32601, format!("Method not found: {method}"))),
    };

    Some(match res {
        Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
        Err((code, message)) => json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } }),
    })
}

pub fn mcp_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "tuerillm_detect_hardware",
            "description": "Detect visible NVIDIA GPUs (VRAM, bandwidth, compute capability, FP8/FP4), host RAM, and CPU threads.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "tuerillm_autotune",
            "description": "Detect hardware + selected model and automatically compute optimal GPU layout, KV cache dtype, ISQ, context window, and max simultaneous users. Optionally apply directly to config.toml.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": { "type": "string", "description": "Local path, cached ref, or Hugging Face repo (optional: uses default configured model if omitted)" },
                    "profile": { "type": "string", "enum": ["balanced", "max_users", "max_context", "latency"], "default": "balanced" },
                    "apply": { "type": "boolean", "description": "Write tuned settings to config.toml", "default": false }
                }
            }
        }),
        json!({
            "name": "tuerillm_catalog_list",
            "description": "List curated popular Hugging Face models supported by TueriLLM across Chat, Omni, STT, TTS, Music, Video, and BERT (Embeddings/Reranker/Classifier).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "modality": { "type": "string", "description": "Optional filter: all, chat, omni, stt, tts, music, video, bert" }
                }
            }
        }),
        json!({
            "name": "tuerillm_hub_search",
            "description": "Search Hugging Face Hub for GGUF, Safetensors, or ONNX models across any modality.",
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": { "type": "string" },
                    "filter": { "type": "string", "description": "Optional HF filter tag (e.g. gguf, automatic-speech-recognition, text-to-speech, text-to-video, sentence-similarity, or empty for all)" },
                    "limit": { "type": "integer", "default": 15 }
                }
            }
        }),
        json!({
            "name": "tuerillm_model_pull",
            "description": "Download a GGUF, Safetensors, ONNX, or multi-component model from Hugging Face and optionally register it in config.toml.",
            "inputSchema": {
                "type": "object",
                "required": ["model"],
                "properties": {
                    "model": { "type": "string", "description": "Hugging Face reference, e.g. Qwen/Qwen3-8B-GGUF:Q4_K_M or openai/whisper-large-v3-turbo" },
                    "dry_run": { "type": "boolean", "default": false },
                    "register_as": { "type": "string", "description": "Optional served model alias to add/update in [[models]]" },
                    "task": { "type": "string", "description": "Optional explicit task: chat, omni, embed, rerank, classify, stt, tts, music, video" }
                }
            }
        }),
        json!({
            "name": "tuerillm_model_list",
            "description": "List all downloaded models in the local cache and all configured [[models]] entries.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "tuerillm_model_remove",
            "description": "Delete a downloaded model from the local cache to free disk space.",
            "inputSchema": {
                "type": "object",
                "required": ["model"],
                "properties": { "model": { "type": "string" } }
            }
        }),
        json!({
            "name": "tuerillm_config_show",
            "description": "Show the active TueriLLM configuration, config file path, and available dotted keys.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "tuerillm_config_set",
            "description": "Atomically update a dotted configuration key (e.g. engine.kv_cache_dtype = fp8, server.port = 8080) or register a [[models]] entry.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": { "type": "string", "description": "Dotted config key, e.g. engine.max_seqs" },
                    "value": { "type": "string", "description": "Value as string (coerced and validated)" },
                    "add_model": {
                        "type": "object",
                        "properties": {
                            "name": { "type": "string" },
                            "source": { "type": "string" },
                            "task": { "type": "string" },
                            "default": { "type": "boolean" }
                        }
                    }
                }
            }
        }),
        json!({
            "name": "tuerillm_security_create_key",
            "description": "Generate a new scoped API key (sk-tllm-...), store only its SHA-256 hash in [[key_policies]], and return the one-time raw token.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string", "description": "Tenant/client name" },
                    "role": { "type": "string", "enum": ["inference", "admin"], "default": "inference" },
                    "models": { "type": "array", "items": { "type": "string" } },
                    "requests_per_minute": { "type": "integer", "default": 0 },
                    "tokens_per_minute": { "type": "integer", "default": 0 }
                }
            }
        }),
        json!({
            "name": "tuerillm_server_status",
            "description": "Inspect live server replicas, KV cache utilization, active sequences, and throughput counters.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
    ]
}

async fn execute_tool(ctx: AdminMcpContext, name: String, args: Value) -> Result<Value> {
    match name.as_str() {
        "tuerillm_detect_hardware" => {
            let hw = HostHardware::detect(ctx.gpus.clone());
            Ok(serde_json::to_value(&hw)?)
        }
        "tuerillm_catalog_list" => {
            let m = args.get("modality").and_then(Value::as_str).unwrap_or("all");
            Ok(serde_json::to_value(catalog::by_modality(m))?)
        }
        "tuerillm_hub_search" => {
            let (c, _) = ctx.load_cfg()?;
            let hub = AdminMcpContext::hub_for(&c)?;
            let query = args.get("query").and_then(Value::as_str).context("missing `query`")?.to_string();
            let filter = args.get("filter").and_then(Value::as_str).and_then(|s| {
                if s.is_empty() {
                    None
                } else {
                    Some(s.to_string())
                }
            });
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(15) as usize;
            let hits = hub.search_filtered(&query, filter.as_deref(), limit).await?;
            Ok(serde_json::to_value(&hits)?)
        }
        "tuerillm_model_pull" => {
            let (mut c, cfg_path) = ctx.load_cfg()?;
            let hub = AdminMcpContext::hub_for(&c)?;
            let model_s = args.get("model").and_then(Value::as_str).context("missing `model`")?.to_string();
            let dry_run = args.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
            let mref = ModelRef::parse(&model_s)?;
            let resolved = hub.resolve(&mref).await?;
            if dry_run {
                return Ok(json!({
                    "dry_run": true,
                    "model_ref": resolved.model_ref.to_string(),
                    "quant": resolved.quant,
                    "total_bytes": resolved.total_bytes(),
                    "files": resolved.files.iter().map(|f| &f.path).collect::<Vec<_>>(),
                    "variants": resolved.variants,
                }));
            }
            let local = hub.pull_resolved(&resolved, |_| {}).await?;
            let reg_alias = args.get("register_as").and_then(Value::as_str).and_then(|s| {
                if s.is_empty() {
                    None
                } else {
                    Some(s.to_string())
                }
            });
            if let Some(alias) = reg_alias {
                let task = args.get("task").and_then(Value::as_str).unwrap_or("").to_string();
                c.models.retain(|m| m.name != alias);
                let is_first = c.models.is_empty();
                c.models.push(ModelEntry {
                    name: alias,
                    source: resolved.model_ref.to_string(),
                    task,
                    default: is_first,
                    ..Default::default()
                });
                write_atomic(&cfg_path, &c.to_toml_string()?)?;
            }
            Ok(json!({
                "status": "downloaded",
                "model_ref": resolved.model_ref.to_string(),
                "quant": resolved.quant,
                "main_path": local.main.display().to_string(),
                "total_bytes": local.total_bytes,
            }))
        }
        "tuerillm_model_list" => {
            let (c, _) = ctx.load_cfg()?;
            let hub = AdminMcpContext::hub_for(&c)?;
            let cached: Vec<Value> = hub
                .list_local()?
                .into_iter()
                .map(|m| {
                    json!({
                        "model_ref": m.model_ref.to_string(),
                        "quant": m.quant,
                        "total_bytes": m.total_bytes,
                        "main_path": m.main.display().to_string(),
                        "has_vision": m.mmproj.is_some(),
                        "has_draft": m.draft.is_some(),
                    })
                })
                .collect();
            Ok(json!({
                "cache_dir": c.cache_dir().display().to_string(),
                "cached_models": cached,
                "configured_models": c.models,
            }))
        }
        "tuerillm_model_remove" => {
            let (c, _) = ctx.load_cfg()?;
            let hub = AdminMcpContext::hub_for(&c)?;
            let model_s = args.get("model").and_then(Value::as_str).context("missing `model`")?;
            let freed = hub.remove(&ModelRef::parse(model_s)?)?;
            Ok(json!({ "removed": model_s, "freed_bytes": freed }))
        }
        "tuerillm_autotune" => {
            let (mut c, cfg_path) = ctx.load_cfg()?;
            let profile =
                args.get("profile").and_then(Value::as_str).map(TuneProfile::parse).unwrap_or(TuneProfile::Balanced);
            let apply = args.get("apply").and_then(Value::as_bool).unwrap_or(false);
            let target = args
                .get("model")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| c.models.first().map(|m| m.source.clone()))
                .context("provide `model` or configure at least one [[models]] entry first")?;
            let task_hint = c
                .models
                .iter()
                .find(|m| m.source == target || m.name == target)
                .and_then(|m| (!m.task.is_empty()).then_some(m.task.as_str()));
            let spec = load_spec_any(&c, &target, task_hint)?;
            let hw = HostHardware::detect(ctx.gpus.clone());
            let rec = autotune(&hw, &spec, profile);
            if apply {
                rec.apply_to(&mut c);
                write_atomic(&cfg_path, &c.to_toml_string()?)?;
            }
            Ok(json!({
                "applied": apply,
                "config_path": cfg_path.display().to_string(),
                "recommendation": rec,
            }))
        }
        "tuerillm_config_show" => {
            let (c, cfg_path) = ctx.load_cfg()?;
            Ok(json!({
                "config_path": cfg_path.display().to_string(),
                "config": c,
            }))
        }
        "tuerillm_config_set" => {
            let (mut c, cfg_path) = ctx.load_cfg()?;
            if let Some(am) = args.get("add_model").and_then(Value::as_object) {
                let mname = am.get("name").and_then(Value::as_str).context("add_model.name required")?;
                let source = am.get("source").and_then(Value::as_str).context("add_model.source required")?;
                let task = am.get("task").and_then(Value::as_str).unwrap_or("").to_string();
                let is_def = am.get("default").and_then(Value::as_bool).unwrap_or(c.models.is_empty());
                if is_def {
                    for existing in &mut c.models {
                        existing.default = false;
                    }
                }
                c.models.retain(|m| m.name != mname);
                c.models.push(ModelEntry {
                    name: mname.to_string(),
                    source: source.to_string(),
                    task,
                    default: is_def,
                    ..Default::default()
                });
                write_atomic(&cfg_path, &c.to_toml_string()?)?;
                return Ok(
                    json!({ "updated": "models", "name": mname, "config_path": cfg_path.display().to_string() }),
                );
            }
            let key = args.get("key").and_then(Value::as_str).context("provide `key` or `add_model`")?;
            let val = args.get("value").and_then(Value::as_str).context("provide `value`")?;
            file_set(&cfg_path, key, val)?;
            Ok(json!({ "updated_key": key, "value": val, "config_path": cfg_path.display().to_string() }))
        }
        "tuerillm_security_create_key" => {
            let (mut c, cfg_path) = ctx.load_cfg()?;
            let tname = args.get("name").and_then(Value::as_str).context("missing `name`")?;
            let role = args.get("role").and_then(Value::as_str).unwrap_or("inference").to_string();
            if !["inference", "admin"].contains(&role.as_str()) {
                bail!("role must be inference or admin");
            }
            let models: Vec<String> = args
                .get("models")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
                .unwrap_or_default();
            let rpm = args.get("requests_per_minute").and_then(Value::as_u64).unwrap_or(0) as u32;
            let tpm = args.get("tokens_per_minute").and_then(Value::as_u64).unwrap_or(0) as u32;

            let raw_secret = format!(
                "sk-tllm-{}{}",
                uuid::Uuid::new_v4().simple(),
                &uuid::Uuid::new_v4().simple().to_string()[..16]
            );
            let hashed = hash_api_key(&raw_secret);
            c.key_policies.retain(|kp| kp.name != tname);
            c.key_policies.push(KeyPolicy {
                name: tname.to_string(),
                key: hashed.clone(),
                role: role.clone(),
                models,
                allow_mcp: true,
                requests_per_minute: rpm,
                tokens_per_minute: tpm,
                daily_token_budget: 0,
                max_concurrent: 0,
            });
            write_atomic(&cfg_path, &c.to_toml_string()?)?;
            Ok(json!({
                "name": tname,
                "role": role,
                "api_key_secret_once": raw_secret,
                "stored_hash": hashed,
                "config_path": cfg_path.display().to_string(),
            }))
        }
        "tuerillm_server_status" => {
            if let Some(st) = &ctx.live_state {
                let models: Vec<Value> = st
                    .models
                    .values()
                    .map(|m| {
                        json!({
                            "name": m.name,
                            "arch": m.arch.name(),
                            "kind": m.kind.as_str(),
                            "max_context": m.max_context,
                            "replicas": m.replicas.len(),
                        })
                    })
                    .collect();
                return Ok(json!({
                    "running": true,
                    "uptime_secs": st.started.elapsed().as_secs(),
                    "http_requests": st.http_requests.load(Relaxed),
                    "http_errors": st.http_errors.load(Relaxed),
                    "models": models,
                }));
            }
            let (c, _) = ctx.load_cfg()?;
            let host = if c.server.host == "0.0.0.0" { "127.0.0.1" } else { c.server.host.as_str() };
            let url = format!("http://{host}:{}/v1/tuerillm/status", c.server.port);
            match reqwest::Client::builder().timeout(std::time::Duration::from_secs(2)).build()?.get(&url).send().await
            {
                Ok(r) if r.status().is_success() => Ok(r.json::<Value>().await?),
                _ => Ok(json!({ "running": false, "checked_url": url })),
            }
        }
        other => bail!("unknown MCP tool {other:?}"),
    }
}

fn load_spec_any(c: &Config, source: &str, task_hint: Option<&str>) -> Result<ModelSpec> {
    let p = Path::new(source);
    if p.exists() {
        if p.is_file() && source.ends_with(".gguf") {
            return ModelSpec::from_gguf(&Gguf::open(p)?);
        }
        return ModelSpec::from_hf_dir(p, task_hint);
    }
    let hub = AdminMcpContext::hub_for(c)?;
    let r = ModelRef::parse(source)?;
    if let Some(local) = hub.find_local(&r) {
        if local.main.extension().and_then(|s| s.to_str()) == Some("gguf") {
            return ModelSpec::from_gguf(&Gguf::open(&local.main)?);
        }
        return ModelSpec::from_hf_dir(&local.main, task_hint);
    }
    bail!("model {source:?} is not downloaded locally yet; call tuerillm_model_pull first")
}
