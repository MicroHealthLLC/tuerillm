//! OpenAI-compatible HTTP server.
//!
//! Endpoints: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
//! plus `/healthz` (process alive), `/readyz` (models loaded, not draining) and
//! `/metrics` (Prometheus) for Kubernetes probes and scraping.

pub mod api;
pub mod gen;
pub mod vision;

use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::Result;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use tllm_core::arch::{Arch, ModelKind};
use tllm_core::config::Config;
use tllm_core::engine::EngineHandle;
use tllm_core::template::ChatTemplate;
use tllm_core::tokenizer::Tokenizer;
use tllm_tools::McpHub;

/// A loaded model: one engine per data-parallel replica.
pub struct ModelRuntime {
    pub name: String,
    pub arch: Arch,
    pub kind: ModelKind,
    pub tokenizer: Arc<Tokenizer>,
    pub template: Option<ChatTemplate>,
    pub replicas: Vec<EngineHandle>,
    /// EOS / end-of-turn ids that end generation.
    pub stop_ids: Vec<u32>,
    pub max_context: usize,
    pub created: u64,
    pub source: String,
}

impl ModelRuntime {
    /// Least-loaded replica (running + waiting).
    pub fn pick_replica(&self) -> &EngineHandle {
        self.replicas
            .iter()
            .min_by_key(|h| h.stats.running.load(Ordering::Relaxed) + h.stats.waiting.load(Ordering::Relaxed))
            .expect("model has at least one replica")
    }
}

pub struct AppState {
    pub config: Config,
    pub models: BTreeMap<String, Arc<ModelRuntime>>,
    pub default_model: Option<String>,
    /// key -> tenant name. Empty = auth disabled.
    pub keys: RwLock<BTreeMap<String, String>>,
    pub mcp: Option<Arc<McpHub>>,
    pub ready: AtomicBool,
    pub limiter: Mutex<HashMap<String, TenantUsage>>,
    pub http_requests: AtomicU64,
    pub http_errors: AtomicU64,
    pub started: Instant,
}

#[derive(Default)]
pub struct TenantUsage {
    window_start: Option<Instant>,
    in_window: u32,
    in_flight: u32,
}

#[derive(Clone)]
pub struct Tenant(pub Arc<str>);

impl AppState {
    pub fn model(&self, name: Option<&str>) -> Result<Arc<ModelRuntime>, api::ApiError> {
        let name = name.filter(|n| !n.is_empty()).or(self.default_model.as_deref());
        match name {
            Some(n) => self.models.get(n).cloned().ok_or_else(|| {
                api::ApiError::new(
                    StatusCode::NOT_FOUND,
                    "model_not_found",
                    format!("model {n:?} is not loaded; see GET /v1/models"),
                )
            }),
            None => Err(api::ApiError::bad_request("no model given and no default model configured")),
        }
    }
}

pub async fn run(state: Arc<AppState>) -> Result<()> {
    let cfg = &state.config.server;
    let app = router(state.clone());
    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("TueriLLM listening on http://{addr} ({} model(s))", state.models.len());

    if cfg.admin_port != 0 {
        let admin = Router::new()
            .route("/healthz", get(healthz))
            .route("/readyz", get(readyz))
            .route("/metrics", get(metrics))
            .with_state(state.clone());
        let a: SocketAddr = format!("{}:{}", cfg.host, cfg.admin_port).parse()?;
        let l = tokio::net::TcpListener::bind(a).await?;
        tracing::info!("admin endpoints on http://{a}");
        tokio::spawn(async move { axum::serve(l, admin).await });
    }

    // SIGHUP reloads the API key file (rotate a Kubernetes Secret without a restart).
    #[cfg(unix)]
    {
        let st = state.clone();
        tokio::spawn(async move {
            let Ok(mut hup) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()) else { return };
            while hup.recv().await.is_some() {
                match st.config.api_keys() {
                    Ok(k) => {
                        tracing::info!("reloaded {} API key(s)", k.len());
                        *st.keys.write().unwrap() = k;
                    }
                    Err(e) => tracing::error!("API key reload failed: {e:#}"),
                }
            }
        });
    }

    let grace = Duration::from_secs(cfg.shutdown_grace_secs);
    let st = state.clone();
    let server = axum::serve(listener, app).with_graceful_shutdown(async move {
        shutdown_signal().await;
        // Fail readiness first so load balancers stop sending traffic, then drain.
        st.ready.store(false, Ordering::SeqCst);
        tracing::info!("shutdown requested: draining for up to {}s", grace.as_secs());
    });
    let st2 = state.clone();
    tokio::select! {
        r = server => r?,
        _ = async {
            shutdown_signal().await;
            tokio::time::sleep(grace + Duration::from_secs(1)).await;
        } => {
            tracing::warn!("grace period over; exiting with {} request(s) in flight", in_flight(&st2));
        }
    }
    Ok(())
}

fn in_flight(st: &AppState) -> u32 {
    st.limiter.lock().unwrap().values().map(|u| u.in_flight).sum()
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            s.recv().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! { _ = ctrl_c => {}, _ = term => {} }
}

pub fn router(state: Arc<AppState>) -> Router {
    let max_body = state.config.server.max_request_mb as usize * 1024 * 1024;
    let v1 = Router::new()
        .route("/v1/models", get(api::list_models))
        .route("/v1/models/{id}", get(api::get_model))
        .route("/v1/chat/completions", post(api::chat_completions))
        .route("/v1/completions", post(api::completions))
        .route("/v1/embeddings", post(api::embeddings))
        .route("/v1/tuerillm/status", get(api::status))
        .layer(middleware::from_fn_with_state(state.clone(), auth_and_limits))
        .layer(axum::extract::DefaultBodyLimit::max(max_body));
    Router::new()
        .merge(v1)
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics))
        .layer(middleware::from_fn_with_state(state.clone(), cors_and_count))
        .with_state(state)
}

async fn healthz() -> &'static str {
    "ok"
}

async fn readyz(State(st): State<Arc<AppState>>) -> Response {
    if st.ready.load(Ordering::SeqCst) {
        "ready".into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "not ready").into_response()
    }
}

async fn metrics(State(st): State<Arc<AppState>>) -> Response {
    if !st.config.server.metrics {
        return StatusCode::NOT_FOUND.into_response();
    }
    use std::fmt::Write;
    let mut o = String::new();
    let _ = writeln!(
        o,
        "# TYPE tuerillm_http_requests_total counter\ntuerillm_http_requests_total {}",
        st.http_requests.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        o,
        "# TYPE tuerillm_http_errors_total counter\ntuerillm_http_errors_total {}",
        st.http_errors.load(Ordering::Relaxed)
    );
    let _ =
        writeln!(o, "# TYPE tuerillm_uptime_seconds gauge\ntuerillm_uptime_seconds {}", st.started.elapsed().as_secs());
    let metrics: [(&str, &str, StatFn); 8] = [
        ("tuerillm_running_sequences", "gauge", |s| s.running.load(Ordering::Relaxed)),
        ("tuerillm_waiting_sequences", "gauge", |s| s.waiting.load(Ordering::Relaxed)),
        ("tuerillm_prompt_tokens_total", "counter", |s| s.prompt_tokens.load(Ordering::Relaxed)),
        ("tuerillm_generated_tokens_total", "counter", |s| s.generated_tokens.load(Ordering::Relaxed)),
        ("tuerillm_prefix_cache_hit_tokens_total", "counter", |s| s.cached_prompt_tokens.load(Ordering::Relaxed)),
        ("tuerillm_preemptions_total", "counter", |s| s.preemptions.load(Ordering::Relaxed)),
        ("tuerillm_engine_steps_total", "counter", |s| s.steps.load(Ordering::Relaxed)),
        ("tuerillm_kv_cache_usage_ratio", "gauge", |s| s.kv_usage_permille.load(Ordering::Relaxed)),
    ];
    for (name, kind, f) in metrics {
        let _ = writeln!(o, "# TYPE {name} {kind}");
        for (m, rt) in &st.models {
            for (i, r) in rt.replicas.iter().enumerate() {
                let v = f(&r.stats);
                if name == "tuerillm_kv_cache_usage_ratio" {
                    let _ = writeln!(o, "{name}{{model=\"{m}\",replica=\"{i}\"}} {:.3}", v as f64 / 1000.0);
                } else {
                    let _ = writeln!(o, "{name}{{model=\"{m}\",replica=\"{i}\"}} {v}");
                }
            }
        }
    }
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], o).into_response()
}

type StatFn = fn(&tllm_core::engine::EngineStats) -> u64;

async fn cors_and_count(State(st): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    st.http_requests.fetch_add(1, Ordering::Relaxed);
    let origin = req.headers().get(header::ORIGIN).cloned();
    let allowed = origin
        .as_ref()
        .and_then(|o| o.to_str().ok())
        .is_some_and(|o| st.config.server.cors_origins.iter().any(|a| a == "*" || a == o));
    let rid = req
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .unwrap_or_else(|| uuid::Uuid::new_v4().simple().to_string());
    let mut resp =
        if req.method() == Method::OPTIONS && allowed { Response::new(Body::empty()) } else { next.run(req).await };
    if resp.status().is_server_error() || resp.status().is_client_error() {
        st.http_errors.fetch_add(1, Ordering::Relaxed);
    }
    let h = resp.headers_mut();
    if let Ok(v) = HeaderValue::from_str(&rid) {
        h.insert("x-request-id", v);
    }
    if allowed {
        if let Some(o) = origin {
            h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, o);
            h.insert(
                header::ACCESS_CONTROL_ALLOW_HEADERS,
                HeaderValue::from_static("authorization, content-type, x-request-id"),
            );
            h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, OPTIONS"));
        }
    }
    resp
}

/// API key check, per-key request rate and concurrency limits.
async fn auth_and_limits(State(st): State<Arc<AppState>>, mut req: Request, next: Next) -> Response {
    let tenant: String = {
        let keys = st.keys.read().unwrap();
        if keys.is_empty() {
            "anonymous".into()
        } else {
            let presented = req
                .headers()
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
                .map(str::trim)
                .or_else(|| req.headers().get("x-api-key").and_then(|v| v.to_str().ok()));
            match presented.and_then(|k| constant_time_lookup(&keys, k)) {
                Some(t) => t,
                None => {
                    return api::ApiError::new(
                        StatusCode::UNAUTHORIZED,
                        "invalid_api_key",
                        "missing or invalid API key",
                    )
                    .into_response();
                }
            }
        }
    };
    let lim = &st.config.limits;
    {
        let mut map = st.limiter.lock().unwrap();
        let u = map.entry(tenant.clone()).or_default();
        let now = Instant::now();
        if u.window_start.is_none_or(|s| now.duration_since(s) >= Duration::from_secs(60)) {
            u.window_start = Some(now);
            u.in_window = 0;
        }
        if lim.requests_per_minute > 0 && u.in_window >= lim.requests_per_minute {
            let retry = 60 - now.duration_since(u.window_start.unwrap()).as_secs();
            let mut r = api::ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_exceeded",
                "requests per minute limit reached",
            )
            .into_response();
            r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from(retry.max(1)));
            return r;
        }
        if lim.max_concurrent_per_key > 0 && u.in_flight >= lim.max_concurrent_per_key {
            return api::ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_exceeded",
                "too many concurrent requests for this key",
            )
            .into_response();
        }
        let queued: u64 =
            st.models.values().flat_map(|m| &m.replicas).map(|r| r.stats.waiting.load(Ordering::Relaxed)).sum();
        if lim.max_queue > 0 && queued >= lim.max_queue as u64 {
            return api::ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "server_busy",
                "server queue is full, retry shortly",
            )
            .into_response();
        }
        u.in_window += 1;
        u.in_flight += 1;
    }
    req.extensions_mut().insert(Tenant(tenant.as_str().into()));
    let guard = InFlight { st: st.clone(), tenant };
    let resp = next.run(req).await;
    // Streaming bodies outlive this point; tie the guard to the body.
    let (parts, body) = resp.into_parts();
    let body = Body::new(GuardedBody { inner: body, _guard: guard });
    Response::from_parts(parts, body)
}

fn constant_time_lookup(keys: &BTreeMap<String, String>, presented: &str) -> Option<String> {
    let mut found = None;
    for (k, t) in keys {
        let a = k.as_bytes();
        let b = presented.as_bytes();
        let mut diff = (a.len() ^ b.len()) as u8;
        for i in 0..a.len().max(b.len()) {
            diff |= a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0);
        }
        if diff == 0 {
            found = Some(t.clone());
        }
    }
    found
}

struct InFlight {
    st: Arc<AppState>,
    tenant: String,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if let Some(u) = self.st.limiter.lock().unwrap().get_mut(&self.tenant) {
            u.in_flight = u.in_flight.saturating_sub(1);
        }
    }
}

struct GuardedBody {
    inner: Body,
    _guard: InFlight,
}

impl http_body::Body for GuardedBody {
    type Data = axum::body::Bytes;
    type Error = axum::Error;
    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        std::pin::Pin::new(&mut self.inner).poll_frame(cx)
    }
    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
}

/// A model runtime on the deterministic mock backend (API dry runs, tests, CI).
pub fn mock_runtime(name: &str, kind: ModelKind, replicas: usize) -> ModelRuntime {
    use tllm_core::engine::{spawn, EngineOptions, MockBackend};
    let tok = Tokenizer::bytes_only();
    let reps = (0..replicas.max(1))
        .map(|i| {
            spawn(
                Box::new(MockBackend::new(tok.vocab_size())),
                EngineOptions { max_batch_tokens: 8192, max_seqs: 256, prefix_cache: true },
                &format!("{name}-{i}"),
            )
        })
        .collect::<Vec<_>>();
    let max_context = reps[0].info.max_context;
    ModelRuntime {
        name: name.into(),
        arch: Arch::Unknown("mock".into()),
        kind,
        stop_ids: tok.eos.into_iter().collect(),
        tokenizer: Arc::new(tok),
        template: None,
        replicas: reps,
        max_context,
        created: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        source: "mock".into(),
    }
}

/// Build the shared state from a config and loaded models.
pub fn build_state(config: Config, models: Vec<ModelRuntime>, mcp: Option<Arc<McpHub>>) -> Result<Arc<AppState>> {
    let keys = config.api_keys()?;
    let mut default_model = (!config.server.default_model.is_empty()).then(|| config.server.default_model.clone());
    if default_model.is_none() {
        let flagged = config.models.iter().find(|m| m.default).map(|m| m.name.clone());
        default_model = flagged.or_else(|| (models.len() == 1).then(|| models[0].name.clone()));
    }
    Ok(Arc::new(AppState {
        config,
        models: models.into_iter().map(|m| (m.name.clone(), Arc::new(m))).collect(),
        default_model,
        keys: RwLock::new(keys),
        mcp,
        ready: AtomicBool::new(true),
        limiter: Mutex::new(HashMap::new()),
        http_requests: AtomicU64::new(0),
        http_errors: AtomicU64::new(0),
        started: Instant::now(),
    }))
}
