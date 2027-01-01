//! OpenAI-compatible HTTP server.
//!
//! Endpoints: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
//! plus `/healthz` (process alive), `/readyz` (models loaded, not draining) and
//! `/metrics` (Prometheus) for Kubernetes probes and scraping.

pub mod api;
pub mod gen;
pub mod mcp_admin;
pub mod media_api;
pub mod vision;

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use axum::body::Body;
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use tllm_core::arch::{Arch, ModelKind};
use tllm_core::config::{verify_api_key, verify_secret, Config, ResolvedKeyPolicy};
use tllm_core::engine::EngineHandle;
use tllm_core::jwt::{
    default_desktop_session_path, remove_session_if_owned, resolve_jwt_secret, unix_now_secs, verify_hs256,
    write_session_0600, DesktopSession, DEFAULT_ALLOWED_ISSUERS, JWT_AUDIENCE,
};
use tllm_core::template::ChatTemplate;
use tllm_core::tokenizer::Tokenizer;
use tllm_tools::McpHub;

/// A loaded model: one engine per data-parallel replica.
pub struct ModelRuntime {
    pub name: String,
    pub arch: Arch,
    pub kind: ModelKind,
    pub tokenizer: Arc<Tokenizer>,
    pub grammar_pieces: Arc<Vec<Vec<u8>>>,
    pub special_mask: Arc<Vec<bool>>,
    pub template: Option<ChatTemplate>,
    pub replicas: Vec<EngineHandle>,
    /// EOS / end-of-turn ids that end generation.
    pub stop_ids: Vec<u32>,
    pub max_context: usize,
    pub created: u64,
    pub source: String,
}

impl ModelRuntime {
    /// Least-loaded replica (running + waiting), with round-robin tie-breaking so a burst of
    /// concurrent requests spreads evenly across DP replicas before engines tick.
    pub fn pick_replica(&self) -> &EngineHandle {
        static RR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = self.replicas.len();
        let start = if n > 1 { RR.fetch_add(1, Ordering::Relaxed) % n } else { 0 };
        (0..n)
            .map(|k| &self.replicas[(start + k) % n])
            .min_by_key(|h| h.stats.running.load(Ordering::Relaxed) + h.stats.waiting.load(Ordering::Relaxed))
            .expect("model has at least one replica")
    }
}

pub struct AppState {
    pub config: Config,
    pub config_file: Option<std::path::PathBuf>,
    pub gpus: Vec<tllm_core::gpu::GpuInfo>,
    pub models: std::collections::BTreeMap<String, Arc<ModelRuntime>>,
    pub default_model: Option<String>,
    /// Server-wide default recurrent loop count (`--loops` / `TLLM_LOOPS`, 1..=4); a request's
    /// `loops` overrides it. `None` = the backend's model default (4 for Dory2).
    pub default_loops: Option<u32>,
    /// Resolved tenant key policies (plaintext or `sha256:` hashed). Empty = auth disabled.
    pub keys: RwLock<Vec<ResolvedKeyPolicy>>,
    /// Optional HS256 JWT secret (raw bytes) enforcing JWT auth on `/v1/*` and `/mcp`.
    pub jwt_secret: Option<Vec<u8>>,
    /// Source file of `jwt_secret` when loaded via `file:/path`, recorded in `DesktopSession`.
    pub jwt_secret_file: Option<std::path::PathBuf>,
    /// Optional owner-only `0600` session file written once bound and removed on shutdown.
    pub session_file: Option<std::path::PathBuf>,
    /// Optional parent process ID watchdog (shuts down cleanly if parent exits).
    pub parent_pid: Option<u32>,
    /// Watch channel triggering graceful shutdown (from `/v1/tuerillm/shutdown`, idle timeout, or parent exit).
    pub shutdown_tx: tokio::sync::watch::Sender<bool>,
    /// Unix epoch seconds of the most recent `/v1/*` or `/mcp` request.
    pub last_activity_secs: AtomicU64,
    pub mcp: Option<Arc<McpHub>>,
    pub ready: AtomicBool,
    pub limiter: Mutex<HashMap<String, TenantUsage>>,
    pub http_requests: AtomicU64,
    pub http_errors: AtomicU64,
    pub auth_failures: AtomicU64,
    pub started: Instant,
}

#[derive(Default)]
pub struct TenantUsage {
    window_start: Option<Instant>,
    in_window: u32,
    tok_window_start: Option<Instant>,
    tokens_in_window: u64,
    day_start: Option<Instant>,
    tokens_in_day: u64,
    in_flight: u32,
}

#[derive(Clone)]
pub struct Tenant(pub Arc<str>);

#[derive(Clone, Debug)]
pub struct TenantAuth {
    pub name: Arc<str>,
    pub role: String,
    pub models: Vec<String>,
    pub allow_mcp: bool,
}

impl TenantAuth {
    pub fn can_use_model(&self, model: &str) -> bool {
        self.models.is_empty() || self.models.iter().any(|m| m == "*" || m == model)
    }
}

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

    /// Resolve a request's `model` to a loaded model plus the loop count a routing alias presets.
    /// Aliases (looped models only): `<model>:k2`, `<model>@k2`, `<model>@loops=2`. An exact name wins.
    pub fn model_routed(&self, name: Option<&str>) -> Result<(Arc<ModelRuntime>, Option<u32>), api::ApiError> {
        if let Some(n) = name.filter(|n| !n.is_empty()) {
            if !self.models.contains_key(n) {
                if let Some((base, k)) = parse_loops_alias(n) {
                    if let Some(m) = self.models.get(base).filter(|m| m.arch.is_looped()) {
                        if !(1..=4).contains(&k) {
                            return Err(api::ApiError::bad_request(format!(
                                "model alias {n:?}: loop count must be between 1 and 4"
                            )));
                        }
                        return Ok((m.clone(), Some(k)));
                    }
                }
            }
        }
        self.model(name).map(|m| (m, None))
    }

    pub fn record_tokens(&self, tenant: &str, tokens: u64) {
        if tokens == 0 {
            return;
        }
        let mut map = self.limiter.lock().unwrap();
        let u = map.entry(tenant.to_string()).or_default();
        let now = Instant::now();
        if u.tok_window_start.is_none_or(|s| now.duration_since(s) >= Duration::from_secs(60)) {
            u.tok_window_start = Some(now);
            u.tokens_in_window = 0;
        }
        if u.day_start.is_none_or(|s| now.duration_since(s) >= Duration::from_secs(86_400)) {
            u.day_start = Some(now);
            u.tokens_in_day = 0;
        }
        u.tokens_in_window = u.tokens_in_window.saturating_add(tokens);
        u.tokens_in_day = u.tokens_in_day.saturating_add(tokens);
    }
}

/// Split `<model>:k2` / `<model>@k2` / `<model>@loops=2` into `(model, K)` (K unvalidated).
pub(crate) fn parse_loops_alias(name: &str) -> Option<(&str, u32)> {
    let (base, suffix) = name.rsplit_once([':', '@'])?;
    let digits = suffix.strip_prefix("loops=").or_else(|| suffix.strip_prefix('k'))?;
    if base.is_empty() || digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((base, digits.parse().ok()?))
}

struct TlsListener {
    tcp: tokio::net::TcpListener,
    acceptor: tokio_rustls::TlsAcceptor,
}

impl axum::serve::Listener for TlsListener {
    type Io = tokio_rustls::server::TlsStream<tokio::net::TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            let (stream, addr) = match self.tcp.accept().await {
                Ok(pair) => pair,
                Err(e) => {
                    tracing::warn!("tcp accept error: {e}");
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    continue;
                }
            };
            match self.acceptor.accept(stream).await {
                Ok(tls) => return (tls, addr),
                Err(e) => tracing::debug!(peer = %addr, "TLS handshake failed: {e}"),
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        self.tcp.local_addr()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PeerAddr(pub SocketAddr);

impl axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_, tokio::net::TcpListener>> for PeerAddr {
    fn connect_info(stream: axum::serve::IncomingStream<'_, tokio::net::TcpListener>) -> Self {
        PeerAddr(*stream.remote_addr())
    }
}

impl axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_, TlsListener>> for PeerAddr {
    fn connect_info(stream: axum::serve::IncomingStream<'_, TlsListener>) -> Self {
        PeerAddr(*stream.remote_addr())
    }
}

/// Check that a PEM certificate chain + private key load as this server's TLS identity
/// (the exact loader `run` uses), for config UIs that want to fail early.
pub fn validate_tls_files(cert_path: &str, key_path: &str) -> Result<()> {
    load_tls_acceptor(cert_path, key_path).map(|_| ())
}

#[allow(deprecated)]
fn load_tls_acceptor(cert_path: &str, key_path: &str) -> Result<tokio_rustls::TlsAcceptor> {
    use rustls_pki_types::pem::PemObject;
    use rustls_pki_types::{CertificateDer, PrivateKeyDer};
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(cert_path)
        .with_context(|| format!("opening TLS cert {cert_path}"))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| format!("parsing PEM certificates from {cert_path}"))?;
    let key =
        PrivateKeyDer::from_pem_file(key_path).with_context(|| format!("reading TLS private key from {key_path}"))?;
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .context("invalid TLS certificate / key pair")?;
    cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(tokio_rustls::TlsAcceptor::from(Arc::new(cfg)))
}

pub async fn run(state: Arc<AppState>) -> Result<()> {
    let cfg = &state.config.server;
    let use_tls = !cfg.tls_cert.is_empty() && !cfg.tls_key.is_empty();
    let tls_acceptor = if use_tls { Some(load_tls_acceptor(&cfg.tls_cert, &cfg.tls_key)?) } else { None };
    let app = router(state.clone()).into_make_service_with_connect_info::<PeerAddr>();
    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let bound = listener.local_addr()?;
    let scheme = if use_tls { "https" } else { "http" };
    tracing::info!("TueriLLM listening on {scheme}://{bound} ({} model(s))", state.models.len());

    // Write owner-only 0600 desktop session file so TueriDev and the local TUI discover the bound port.
    let my_pid = std::process::id();
    let mut written_sessions: Vec<std::path::PathBuf> = Vec::new();
    if let Some(ref sess_path) = state.session_file {
        let auth_mode = if state.jwt_secret.is_some() {
            "jwt"
        } else if !state.keys.read().unwrap().is_empty() {
            "api_key"
        } else {
            "open"
        };
        let sess = DesktopSession {
            url: format!("{scheme}://{}:{}", bound.ip(), bound.port()),
            host: bound.ip().to_string(),
            port: bound.port(),
            tls: use_tls,
            tls_cert: use_tls.then(|| cfg.tls_cert.clone()),
            pid: my_pid,
            mode: cfg.mode.as_str().into(),
            auth: auth_mode.into(),
            jwt_secret_file: state.jwt_secret_file.as_ref().map(|p| p.display().to_string()),
            models: state.models.keys().cloned().collect(),
        };
        if let Err(e) = write_session_0600(sess_path, &sess) {
            tracing::warn!("failed writing desktop session file {}: {e:#}", sess_path.display());
        } else {
            written_sessions.push(sess_path.clone());
        }
        if cfg.mode == tllm_core::config::RunMode::Desktop {
            let default_path = default_desktop_session_path();
            if default_path != *sess_path && write_session_0600(&default_path, &sess).is_ok() {
                written_sessions.push(default_path);
            }
        }
    }

    // Idle auto-unload watchdog: cleanly exit to release VRAM/RAM when unused.
    if cfg.idle_timeout_secs > 0 {
        let st_idle = state.clone();
        let ttl = cfg.idle_timeout_secs;
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(2));
            loop {
                interval.tick().await;
                if *st_idle.shutdown_tx.borrow() {
                    break;
                }
                let idle_for = unix_now_secs().saturating_sub(st_idle.last_activity_secs.load(Ordering::Relaxed));
                if idle_for >= ttl && in_flight(&st_idle) == 0 && engine_active(&st_idle) == 0 {
                    tracing::info!(idle_secs = idle_for, "idle timeout reached; unloading models and shutting down");
                    st_idle.ready.store(false, Ordering::SeqCst);
                    let _ = st_idle.shutdown_tx.send(true);
                    break;
                }
            }
        });
    }

    // Parent-PID watchdog: if the launching TueriDev process exits (even SIGKILL), release VRAM/RAM.
    if let Some(ppid) = state.parent_pid {
        let st_parent = state.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(2));
            loop {
                interval.tick().await;
                if *st_parent.shutdown_tx.borrow() {
                    break;
                }
                if !is_process_alive(ppid) {
                    tracing::info!(parent_pid = ppid, "parent process exited; unloading models and shutting down");
                    st_parent.ready.store(false, Ordering::SeqCst);
                    let _ = st_parent.shutdown_tx.send(true);
                    break;
                }
            }
        });
    }

    if cfg.admin_port != 0 {
        let admin = Router::new()
            .route("/healthz", get(api::healthz))
            .route("/health", get(api::healthz))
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
                match st.config.resolved_key_policies() {
                    Ok(k) => {
                        tracing::info!("reloaded {} API key policy/policies", k.len());
                        *st.keys.write().unwrap() = k;
                    }
                    Err(e) => tracing::error!("API key reload failed: {e:#}"),
                }
            }
        });
    }

    let grace = Duration::from_secs(cfg.shutdown_grace_secs);
    let st = state.clone();
    let st2 = state.clone();
    let rx1 = state.shutdown_tx.subscribe();
    let rx2 = state.shutdown_tx.subscribe();
    if let Some(acceptor) = tls_acceptor {
        let tls_listener = TlsListener { tcp: listener, acceptor };
        let server = axum::serve(tls_listener, app).with_graceful_shutdown(async move {
            shutdown_signal(rx1).await;
            st.ready.store(false, Ordering::SeqCst);
            tracing::info!("shutdown requested: draining for up to {}s", grace.as_secs());
        });
        tokio::select! {
            r = server => r?,
            _ = async {
                shutdown_signal(rx2).await;
                tokio::time::sleep(grace + Duration::from_secs(1)).await;
            } => {
                tracing::warn!("grace period over; exiting with {} request(s) in flight", in_flight(&st2));
            }
        }
    } else {
        let server = axum::serve(listener, app).with_graceful_shutdown(async move {
            shutdown_signal(rx1).await;
            st.ready.store(false, Ordering::SeqCst);
            tracing::info!("shutdown requested: draining for up to {}s", grace.as_secs());
        });
        tokio::select! {
            r = server => r?,
            _ = async {
                shutdown_signal(rx2).await;
                tokio::time::sleep(grace + Duration::from_secs(1)).await;
            } => {
                tracing::warn!("grace period over; exiting with {} request(s) in flight", in_flight(&st2));
            }
        }
    }
    for sess_path in &written_sessions {
        remove_session_if_owned(sess_path, my_pid);
    }
    Ok(())
}

fn in_flight(st: &AppState) -> u32 {
    st.limiter.lock().unwrap().values().map(|u| u.in_flight).sum()
}

fn engine_active(st: &AppState) -> u64 {
    st.models
        .values()
        .flat_map(|m| m.replicas.iter())
        .map(|r| r.stats.running.load(Ordering::Relaxed) + r.stats.waiting.load(Ordering::Relaxed))
        .sum()
}

fn is_process_alive(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        std::path::Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        std::process::Command::new("ps")
            .args(["-p", &pid.to_string(), "-o", "pid="])
            .output()
            .map(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).trim().is_empty())
            .unwrap_or(true)
    }
    #[cfg(windows)]
    {
        std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).contains(&pid.to_string()))
            .unwrap_or(true)
    }
}

async fn shutdown_signal(mut rx: tokio::sync::watch::Receiver<bool>) {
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
    let programmatic = async move {
        while !*rx.borrow() {
            if rx.changed().await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    };
    tokio::select! { _ = ctrl_c => {}, _ = term => {}, _ = programmatic => {} }
}

pub fn router(state: Arc<AppState>) -> Router {
    let max_body = state.config.server.max_request_mb as usize * 1024 * 1024;
    let v1 = Router::new()
        .route("/v1/models", get(api::list_models))
        .route("/v1/models/{id}", get(api::get_model))
        .route("/v1/chat/completions", post(api::chat_completions))
        .route("/v1/completions", post(api::completions))
        .route("/v1/responses", post(api::responses))
        .route("/v1/embeddings", post(api::embeddings))
        .route("/v1/rerank", post(media_api::rerank))
        .route("/rerank", post(media_api::rerank))
        .route("/v1/classify", post(media_api::classify))
        .route("/classify", post(media_api::classify))
        .route("/v1/audio/transcriptions", post(media_api::audio_transcriptions))
        .route("/v1/audio/translations", post(media_api::audio_translations))
        .route("/v1/audio/speech", post(media_api::audio_speech))
        .route("/v1/audio/generations", post(media_api::music_generations))
        .route("/v1/music/generations", post(media_api::music_generations))
        .route("/v1/videos/generations", post(media_api::video_generations))
        .route("/v1/tokenize", post(api::tokenize))
        .route("/tokenize", post(api::tokenize))
        .route("/v1/detokenize", post(api::detokenize))
        .route("/detokenize", post(api::detokenize))
        .route("/v1/tuerillm/status", get(api::status))
        .route("/v1/tuerillm/shutdown", post(api::shutdown))
        .route("/mcp", post(mcp_admin::http_handler))
        .layer(middleware::from_fn_with_state(state.clone(), auth_and_limits))
        .layer(axum::extract::DefaultBodyLimit::max(max_body));
    Router::new()
        .merge(v1)
        .route("/version", get(api::version))
        .route("/healthz", get(healthz))
        .route("/health", get(healthz))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics))
        .layer(middleware::from_fn_with_state(state.clone(), cors_and_count))
        .with_state(state)
}

pub async fn healthz() -> &'static str {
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
    let _ = writeln!(
        o,
        "# TYPE tuerillm_auth_failures_total counter\ntuerillm_auth_failures_total {}",
        st.auth_failures.load(Ordering::Relaxed)
    );
    let _ =
        writeln!(o, "# TYPE tuerillm_uptime_seconds gauge\ntuerillm_uptime_seconds {}", st.started.elapsed().as_secs());
    let metrics: [(&str, &str, StatFn); 16] = [
        ("tuerillm_running_sequences", "gauge", |s| s.running.load(Ordering::Relaxed)),
        ("tuerillm_waiting_sequences", "gauge", |s| s.waiting.load(Ordering::Relaxed)),
        ("tuerillm_prompt_tokens_total", "counter", |s| s.prompt_tokens.load(Ordering::Relaxed)),
        ("tuerillm_generated_tokens_total", "counter", |s| s.generated_tokens.load(Ordering::Relaxed)),
        ("tuerillm_prefix_cache_hit_tokens_total", "counter", |s| s.cached_prompt_tokens.load(Ordering::Relaxed)),
        ("tuerillm_preemptions_total", "counter", |s| s.preemptions.load(Ordering::Relaxed)),
        ("tuerillm_engine_steps_total", "counter", |s| s.steps.load(Ordering::Relaxed)),
        ("tuerillm_kv_cache_usage_ratio", "gauge", |s| s.kv_usage_permille.load(Ordering::Relaxed)),
        ("tuerillm_spec_draft_tokens_total", "counter", |s| s.spec_drafted.load(Ordering::Relaxed)),
        ("tuerillm_spec_accepted_tokens_total", "counter", |s| s.spec_accepted.load(Ordering::Relaxed)),
        ("tuerillm_spec_rounds_total", "counter", |s| s.spec_rounds.load(Ordering::Relaxed)),
        ("tuerillm_spec_draft_microseconds_total", "counter", |s| s.spec_draft_us.load(Ordering::Relaxed)),
        ("tuerillm_spec_verify_microseconds_total", "counter", |s| s.spec_verify_us.load(Ordering::Relaxed)),
        ("tuerillm_async_steps_total", "counter", |s| s.async_steps.load(Ordering::Relaxed)),
        ("tuerillm_async_overlapped_steps_total", "counter", |s| s.overlap_steps.load(Ordering::Relaxed)),
        ("tuerillm_async_gpu_gap_microseconds_total", "counter", |s| s.gpu_gap_us.load(Ordering::Relaxed)),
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
    let _ = writeln!(o, "# TYPE tuerillm_spec_mean_accepted_length gauge");
    for (m, rt) in &st.models {
        for (i, r) in rt.replicas.iter().enumerate() {
            let rounds = r.stats.spec_rounds.load(Ordering::Relaxed);
            let accepted = r.stats.spec_accepted.load(Ordering::Relaxed);
            let mean = if rounds > 0 { 1.0 + accepted as f64 / rounds as f64 } else { 0.0 };
            let _ = writeln!(o, "tuerillm_spec_mean_accepted_length{{model=\"{m}\",replica=\"{i}\"}} {mean:.3}");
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
    h.insert("x-content-type-options", HeaderValue::from_static("nosniff"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if allowed {
        if let Some(o) = origin {
            h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, o);
            h.insert(
                header::ACCESS_CONTROL_ALLOW_HEADERS,
                HeaderValue::from_static("authorization, x-api-key, content-type, x-request-id, mcp-session-id"),
            );
            h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, OPTIONS"));
        }
    }
    resp
}

fn ip_matches_rule(ip: IpAddr, rule: &str) -> bool {
    let rule = rule.trim();
    if rule == "*" {
        return true;
    }
    if let Ok(exact) = rule.parse::<IpAddr>() {
        return exact == ip;
    }
    if let Some((net_s, mask_s)) = rule.split_once('/') {
        if let (Ok(IpAddr::V4(net)), Ok(prefix), IpAddr::V4(v4)) = (net_s.parse::<IpAddr>(), mask_s.parse::<u32>(), ip)
        {
            if prefix <= 32 {
                let mask = if prefix == 0 { 0 } else { !0u32 << (32 - prefix) };
                return (u32::from(v4) & mask) == (u32::from(net) & mask);
            }
        }
    }
    false
}

/// Optional IP allowlist, constant-time API key check (raw + `sha256:`), per-key ACLs, RPM, TPM & daily token quotas.
async fn auth_and_limits(State(st): State<Arc<AppState>>, mut req: Request, next: Next) -> Response {
    if !st.config.security.ip_allowlist.is_empty() {
        let peer_ip = req.extensions().get::<ConnectInfo<PeerAddr>>().map(|ci| ci.0 .0.ip());
        if let Some(ip) = peer_ip {
            if !st.config.security.ip_allowlist.iter().any(|r| ip_matches_rule(ip, r)) {
                st.auth_failures.fetch_add(1, Ordering::Relaxed);
                if st.config.security.audit_log {
                    tracing::warn!(%ip, path = %req.uri().path(), "audit: ip_allowlist_denied");
                }
                return api::ApiError::new(StatusCode::FORBIDDEN, "ip_not_allowed", "client IP is not in ip_allowlist")
                    .into_response();
            }
        }
    }

    let presented = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        .map(str::trim)
        .or_else(|| req.headers().get("x-api-key").and_then(|v| v.to_str().ok()).map(str::trim));

    let pol: ResolvedKeyPolicy = {
        let keys = st.keys.read().unwrap();
        let mcp_key = st.config.server.mcp_api_key.trim();
        if let Some(ref secret) = st.jwt_secret {
            if let Some(claims) =
                presented.and_then(|tok| verify_hs256(secret, tok, JWT_AUDIENCE, DEFAULT_ALLOWED_ISSUERS))
            {
                ResolvedKeyPolicy {
                    name: claims.sub,
                    secret_or_hash: String::new(),
                    role: claims.role,
                    models: vec![],
                    allow_mcp: true,
                    requests_per_minute: st.config.limits.requests_per_minute,
                    tokens_per_minute: st.config.limits.tokens_per_minute,
                    daily_token_budget: st.config.limits.daily_token_budget,
                    max_concurrent: st.config.limits.max_concurrent_per_key,
                }
            } else {
                st.auth_failures.fetch_add(1, Ordering::Relaxed);
                if st.config.security.audit_log {
                    tracing::warn!(path = %req.uri().path(), "audit: invalid_jwt");
                }
                return api::ApiError::new(StatusCode::UNAUTHORIZED, "invalid_jwt", "missing, expired, or invalid JWT")
                    .into_response();
            }
        } else if req.uri().path() == "/mcp" && !mcp_key.is_empty() {
            if presented.is_some_and(|k| verify_secret(mcp_key, k)) {
                ResolvedKeyPolicy {
                    name: "mcp-admin".into(),
                    secret_or_hash: String::new(),
                    role: "admin".into(),
                    models: vec![],
                    allow_mcp: true,
                    requests_per_minute: st.config.limits.requests_per_minute,
                    tokens_per_minute: st.config.limits.tokens_per_minute,
                    daily_token_budget: st.config.limits.daily_token_budget,
                    max_concurrent: st.config.limits.max_concurrent_per_key,
                }
            } else if let Some(p) = presented.and_then(|k| verify_api_key(&keys, k)).filter(|p| p.role == "admin") {
                p
            } else {
                st.auth_failures.fetch_add(1, Ordering::Relaxed);
                if st.config.security.audit_log {
                    tracing::warn!(path = %req.uri().path(), "audit: invalid_mcp_api_key");
                }
                return api::ApiError::new(
                    StatusCode::UNAUTHORIZED,
                    "invalid_mcp_api_key",
                    "missing or invalid MCP API key",
                )
                .into_response();
            }
        } else if keys.is_empty() {
            ResolvedKeyPolicy {
                name: "anonymous".into(),
                secret_or_hash: String::new(),
                role: "admin".into(),
                models: vec![],
                allow_mcp: true,
                requests_per_minute: st.config.limits.requests_per_minute,
                tokens_per_minute: st.config.limits.tokens_per_minute,
                daily_token_budget: st.config.limits.daily_token_budget,
                max_concurrent: st.config.limits.max_concurrent_per_key,
            }
        } else {
            match presented.and_then(|k| verify_api_key(&keys, k)) {
                Some(p) => p,
                None => {
                    st.auth_failures.fetch_add(1, Ordering::Relaxed);
                    if st.config.security.audit_log {
                        tracing::warn!(path = %req.uri().path(), "audit: invalid_api_key");
                    }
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

    st.last_activity_secs.store(unix_now_secs(), Ordering::Relaxed);
    let tenant = pol.name.clone();
    let lim = &st.config.limits;
    {
        let mut map = st.limiter.lock().unwrap();
        let u = map.entry(tenant.clone()).or_default();
        let now = Instant::now();
        if u.window_start.is_none_or(|s| now.duration_since(s) >= Duration::from_secs(60)) {
            u.window_start = Some(now);
            u.in_window = 0;
        }
        if u.tok_window_start.is_none_or(|s| now.duration_since(s) >= Duration::from_secs(60)) {
            u.tok_window_start = Some(now);
            u.tokens_in_window = 0;
        }
        if u.day_start.is_none_or(|s| now.duration_since(s) >= Duration::from_secs(86_400)) {
            u.day_start = Some(now);
            u.tokens_in_day = 0;
        }
        if pol.requests_per_minute > 0 && u.in_window >= pol.requests_per_minute {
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
        if pol.tokens_per_minute > 0 && u.tokens_in_window >= pol.tokens_per_minute as u64 {
            let retry = 60 - now.duration_since(u.tok_window_start.unwrap()).as_secs();
            let mut r = api::ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "tokens_per_minute_exceeded",
                "tokens per minute limit reached for this key",
            )
            .into_response();
            r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from(retry.max(1)));
            return r;
        }
        if pol.daily_token_budget > 0 && u.tokens_in_day >= pol.daily_token_budget {
            return api::ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "quota_exceeded",
                "daily token budget exhausted for this key",
            )
            .into_response();
        }
        if pol.max_concurrent > 0 && u.in_flight >= pol.max_concurrent {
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
    if st.config.security.audit_log {
        tracing::info!(tenant = %tenant, role = %pol.role, path = %req.uri().path(), "audit: request_authorized");
    }
    req.extensions_mut().insert(Tenant(tenant.as_str().into()));
    req.extensions_mut().insert(TenantAuth {
        name: tenant.as_str().into(),
        role: pol.role,
        models: pol.models,
        allow_mcp: pol.allow_mcp,
    });
    let guard = InFlight { st: st.clone(), tenant };
    let resp = next.run(req).await;
    // Streaming bodies outlive this point; tie the guard to the body.
    let (parts, body) = resp.into_parts();
    let body = Body::new(GuardedBody { inner: body, _guard: guard });
    Response::from_parts(parts, body)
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
    let opts = tllm_core::engine::EngineOptions {
        max_batch_tokens: 8192,
        max_seqs: 256,
        prefix_cache: true,
        ..Default::default()
    };
    mock_runtime_with(name, kind, replicas, opts)
}

/// [`mock_runtime`] with explicit engine options (e.g. async scheduling in tests).
pub fn mock_runtime_with(
    name: &str,
    kind: ModelKind,
    replicas: usize,
    opts: tllm_core::engine::EngineOptions,
) -> ModelRuntime {
    use tllm_core::engine::{spawn, MockBackend};
    let tok = Tokenizer::bytes_only();
    let grammar_pieces = Arc::new(tok.grammar_pieces());
    let special_mask = Arc::new(tok.special_mask().to_vec());
    let reps = (0..replicas.max(1))
        .map(|i| spawn(Box::new(MockBackend::new(tok.vocab_size())), opts, &format!("{name}-{i}")))
        .collect::<Vec<_>>();
    let max_context = reps[0].info.max_context;
    ModelRuntime {
        name: name.into(),
        arch: Arch::Unknown("mock".into()),
        kind,
        stop_ids: tok.eos.into_iter().collect(),
        tokenizer: Arc::new(tok),
        grammar_pieces,
        special_mask,
        template: None,
        replicas: reps,
        max_context,
        created: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        source: "mock".into(),
    }
}

/// Build the shared state from a config and loaded models.
pub fn build_state(config: Config, models: Vec<ModelRuntime>, mcp: Option<Arc<McpHub>>) -> Result<Arc<AppState>> {
    build_state_with_meta(config, None, vec![], models, mcp)
}

/// Build the shared state with optional config file path and discovered GPU info (for `/mcp` AutoTune).
pub fn build_state_with_meta(
    config: Config,
    config_file: Option<std::path::PathBuf>,
    gpus: Vec<tllm_core::gpu::GpuInfo>,
    models: Vec<ModelRuntime>,
    mcp: Option<Arc<McpHub>>,
) -> Result<Arc<AppState>> {
    build_state_with_runtime(config, config_file, gpus, models, mcp, None, None, None)
}

/// Build the shared state with optional desktop session file and parent-PID watchdog.
#[allow(clippy::too_many_arguments)]
pub fn build_state_with_runtime(
    config: Config,
    config_file: Option<std::path::PathBuf>,
    gpus: Vec<tllm_core::gpu::GpuInfo>,
    models: Vec<ModelRuntime>,
    mcp: Option<Arc<McpHub>>,
    session_file: Option<std::path::PathBuf>,
    parent_pid: Option<u32>,
    default_loops: Option<u32>,
) -> Result<Arc<AppState>> {
    let keys = config.resolved_key_policies()?;
    let (jwt_secret, jwt_secret_file) = match resolve_jwt_secret(&config.server.jwt_secret)? {
        Some((bytes, file)) => (Some(bytes), file),
        None => (None, None),
    };
    let mut default_model = (!config.server.default_model.is_empty()).then(|| config.server.default_model.clone());
    if default_model.is_none() {
        let flagged = config.models.iter().find(|m| m.default).map(|m| m.name.clone());
        default_model = flagged.or_else(|| (models.len() == 1).then(|| models[0].name.clone()));
    }
    let (shutdown_tx, _) = tokio::sync::watch::channel(false);
    Ok(Arc::new(AppState {
        config,
        config_file,
        gpus,
        models: models.into_iter().map(|m| (m.name.clone(), Arc::new(m))).collect(),
        default_model,
        default_loops,
        keys: RwLock::new(keys),
        jwt_secret,
        jwt_secret_file,
        session_file,
        parent_pid,
        shutdown_tx,
        last_activity_secs: AtomicU64::new(unix_now_secs()),
        mcp,
        ready: AtomicBool::new(true),
        limiter: Mutex::new(HashMap::new()),
        http_requests: AtomicU64::new(0),
        http_errors: AtomicU64::new(0),
        auth_failures: AtomicU64::new(0),
        started: Instant::now(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_replica_round_robins_ties_and_prefers_less_loaded() {
        let rt = mock_runtime("dp2", ModelKind::Chat, 2);
        let p0 = Arc::as_ptr(&rt.replicas[0].stats);
        let p1 = Arc::as_ptr(&rt.replicas[1].stats);
        let mut c0 = 0usize;
        let mut c1 = 0usize;
        for _ in 0..32 {
            let p = Arc::as_ptr(&rt.pick_replica().stats);
            if p == p0 {
                c0 += 1;
            } else if p == p1 {
                c1 += 1;
            }
        }
        assert_eq!((c0, c1), (16, 16));
        rt.replicas[0].stats.running.store(4, Ordering::Relaxed);
        for _ in 0..8 {
            assert_eq!(Arc::as_ptr(&rt.pick_replica().stats), p1);
        }
    }
}
