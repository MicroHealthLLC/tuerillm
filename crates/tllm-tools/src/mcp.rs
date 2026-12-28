//! Model Context Protocol client (hand-written JSON-RPC 2.0).
//!
//! Supports the stdio transport (newline-delimited JSON over a child process'
//! stdin/stdout, or any `AsyncRead`/`AsyncWrite` pair) and the Streamable HTTP
//! transport (POST + JSON or SSE responses, `Mcp-Session-Id` tracking).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use anyhow::{anyhow, bail, Context as _, Result};
use futures_util::future::BoxFuture;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use crate::types::{ToolDef, ToolInvoker, ToolOutput};

/// Protocol version we request.
pub const PROTOCOL_VERSION: &str = "2025-06-18";
/// Protocol versions we know how to speak (server may answer any of these).
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];
/// Separator between server name and tool name in namespaced tool names.
pub const NAMESPACE_SEP: &str = "__";

fn default_true() -> bool {
    true
}
fn default_timeout() -> u64 {
    60
}

/// Configuration for one MCP server.
///
/// TOML example:
/// ```toml
/// [[mcp]]
/// name = "fs"
/// type = "stdio"
/// command = "mcp-fs"
/// args = ["/data"]
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    #[serde(flatten)]
    pub transport: McpTransport,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum McpTransport {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: BTreeMap<String, String>,
    },
    Http {
        url: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        api_key: String,
        #[serde(default)]
        headers: BTreeMap<String, String>,
    },
}

/// MCP-level errors.
#[derive(Debug, thiserror::Error)]
pub enum McpError {
    #[error("JSON-RPC error {code}: {message}")]
    Rpc { code: i64, message: String, data: Option<Value> },
    #[error("request {method} timed out after {secs:.1}s")]
    Timeout { method: String, secs: f64 },
    #[error("connection closed")]
    Closed,
}

// ---------------------------------------------------------------------------
// Transports
// ---------------------------------------------------------------------------

trait RpcTransport: Send + Sync {
    /// Send a request and return the full JSON-RPC response message with the given id.
    fn request<'a>(&'a self, id: u64, msg: Value, timeout: Duration) -> BoxFuture<'a, Result<Value>>;
    /// Send a notification (no response expected).
    fn notify<'a>(&'a self, msg: Value) -> BoxFuture<'a, Result<()>>;
    /// Called after initialize with the negotiated protocol version.
    fn set_protocol_version(&self, _v: &str) {}
}

fn id_of(msg: &Value) -> Option<u64> {
    match msg.get("id")? {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => s.parse().ok(),
        _ => None,
    }
}

fn is_response(msg: &Value) -> bool {
    msg.get("method").is_none() && (msg.get("result").is_some() || msg.get("error").is_some())
}

type Pending = Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>;
type SharedWriter = Arc<tokio::sync::Mutex<Box<dyn AsyncWrite + Send + Unpin>>>;

async fn write_line(writer: &SharedWriter, msg: &Value) -> Result<()> {
    let mut line = serde_json::to_vec(msg)?;
    line.push(b'\n');
    let mut w = writer.lock().await;
    w.write_all(&line).await.map_err(|_| McpError::Closed)?;
    w.flush().await.map_err(|_| McpError::Closed)?;
    Ok(())
}

struct StdioTransport {
    writer: SharedWriter,
    pending: Pending,
    reader_task: JoinHandle<()>,
    // Held so the child is killed (kill_on_drop) when the transport drops.
    _child: Option<tokio::process::Child>,
}

impl StdioTransport {
    fn new<R, W>(server: String, reader: R, writer: W, child: Option<tokio::process::Child>) -> Self
    where
        R: AsyncRead + Send + Unpin + 'static,
        W: AsyncWrite + Send + Unpin + 'static,
    {
        let writer: SharedWriter = Arc::new(tokio::sync::Mutex::new(Box::new(writer)));
        let pending: Pending = Arc::default();
        let reader_task = tokio::spawn(Self::read_loop(server, reader, writer.clone(), pending.clone()));
        StdioTransport { writer, pending, reader_task, _child: child }
    }

    async fn read_loop<R: AsyncRead + Unpin>(server: String, reader: R, writer: SharedWriter, pending: Pending) {
        let mut lines = BufReader::new(reader).lines();
        loop {
            let line = match lines.next_line().await {
                Ok(Some(l)) => l,
                Ok(None) => break,
                Err(e) => {
                    tracing::warn!(server = %server, "MCP stdout read error: {e}");
                    break;
                }
            };
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let msg: Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(_) => {
                    tracing::debug!(server = %server, "non-JSON line from MCP server: {line}");
                    continue;
                }
            };
            let msgs = match msg {
                Value::Array(a) => a,
                m => vec![m],
            };
            for msg in msgs {
                if let Some(method) = msg.get("method").and_then(Value::as_str) {
                    if msg.get("id").is_some() {
                        // Server -> client request: answer ping, refuse the rest.
                        let reply = if method == "ping" {
                            json!({"jsonrpc":"2.0","id":msg["id"],"result":{}})
                        } else {
                            json!({"jsonrpc":"2.0","id":msg["id"],
                                   "error":{"code":-32601,"message":format!("method not supported: {method}")}})
                        };
                        let _ = write_line(&writer, &reply).await;
                    } else {
                        tracing::trace!(server = %server, "MCP notification {method}");
                    }
                    continue;
                }
                if let Some(id) = id_of(&msg) {
                    let tx = pending.lock().unwrap().remove(&id);
                    if let Some(tx) = tx {
                        let _ = tx.send(msg);
                    }
                }
            }
        }
        // Drop all waiters: they observe a closed channel.
        pending.lock().unwrap().clear();
        tracing::debug!(server = %server, "MCP stdio reader finished");
    }
}

impl Drop for StdioTransport {
    fn drop(&mut self) {
        self.reader_task.abort();
    }
}

impl RpcTransport for StdioTransport {
    fn request<'a>(&'a self, id: u64, msg: Value, timeout: Duration) -> BoxFuture<'a, Result<Value>> {
        Box::pin(async move {
            let (tx, rx) = oneshot::channel();
            self.pending.lock().unwrap().insert(id, tx);
            if let Err(e) = write_line(&self.writer, &msg).await {
                self.pending.lock().unwrap().remove(&id);
                return Err(e);
            }
            match tokio::time::timeout(timeout, rx).await {
                Ok(Ok(v)) => Ok(v),
                Ok(Err(_)) => Err(McpError::Closed.into()),
                Err(_) => {
                    self.pending.lock().unwrap().remove(&id);
                    let cancel = json!({"jsonrpc":"2.0","method":"notifications/cancelled",
                                        "params":{"requestId":id,"reason":"timeout"}});
                    let _ = write_line(&self.writer, &cancel).await;
                    Err(McpError::Timeout {
                        method: msg["method"].as_str().unwrap_or("?").to_string(),
                        secs: timeout.as_secs_f64(),
                    }
                    .into())
                }
            }
        })
    }

    fn notify<'a>(&'a self, msg: Value) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move { write_line(&self.writer, &msg).await })
    }
}

struct HttpTransport {
    client: reqwest::Client,
    url: String,
    headers: BTreeMap<String, String>,
    session: Mutex<Option<String>>,
    protocol: Mutex<Option<String>>,
}

impl HttpTransport {
    async fn post(&self, msg: &Value) -> Result<reqwest::Response> {
        let mut req = self
            .client
            .post(&self.url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream");
        for (k, v) in &self.headers {
            req = req.header(k, v);
        }
        if let Some(s) = self.session.lock().unwrap().clone() {
            req = req.header("Mcp-Session-Id", s);
        }
        if let Some(p) = self.protocol.lock().unwrap().clone() {
            req = req.header("MCP-Protocol-Version", p);
        }
        let resp = req.body(serde_json::to_vec(msg)?).send().await?;
        if let Some(s) = resp.headers().get("mcp-session-id").and_then(|v| v.to_str().ok()) {
            *self.session.lock().unwrap() = Some(s.to_string());
        }
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!("MCP HTTP {status}: {}", body.chars().take(500).collect::<String>());
        }
        Ok(resp)
    }

    async fn request_inner(&self, id: u64, msg: Value) -> Result<Value> {
        let resp = self.post(&msg).await?;
        let ctype = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ctype.starts_with("text/event-stream") {
            let mut stream = resp.bytes_stream();
            let mut parser = SseParser::default();
            while let Some(chunk) = stream.next().await {
                for data in parser.push(&chunk?) {
                    if let Some(m) = match_response(&data, id) {
                        return Ok(m);
                    }
                }
            }
            for data in parser.finish() {
                if let Some(m) = match_response(&data, id) {
                    return Ok(m);
                }
            }
            bail!("SSE stream ended without a response to request {id}")
        } else {
            let body = resp.bytes().await?;
            let v: Value = serde_json::from_slice(&body).context("invalid JSON response from MCP server")?;
            let found = match v {
                Value::Array(items) => items.into_iter().find(|m| is_response(m) && id_of(m) == Some(id)),
                m if is_response(&m) && id_of(&m) == Some(id) => Some(m),
                _ => None,
            };
            found.ok_or_else(|| anyhow!("MCP response did not contain a reply to request {id}"))
        }
    }
}

fn match_response(data: &str, id: u64) -> Option<Value> {
    let v: Value = serde_json::from_str(data).ok()?;
    match v {
        Value::Array(items) => items.into_iter().find(|m| is_response(m) && id_of(m) == Some(id)),
        m if is_response(&m) && id_of(&m) == Some(id) => Some(m),
        _ => None,
    }
}

/// Minimal incremental SSE parser that yields the `data` payload of each event.
#[derive(Default)]
struct SseParser {
    buf: Vec<u8>,
    data: Vec<String>,
}

impl SseParser {
    fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let line = String::from_utf8_lossy(&line);
            if line.is_empty() {
                if !self.data.is_empty() {
                    out.push(self.data.join("\n"));
                    self.data.clear();
                }
            } else if let Some(rest) = line.strip_prefix("data:") {
                self.data.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
            }
        }
        out
    }

    fn finish(&mut self) -> Vec<String> {
        let mut out = self.push(b"\n\n");
        if !self.buf.is_empty() {
            out.extend(self.push(b"\n"));
        }
        out
    }
}

impl RpcTransport for HttpTransport {
    fn request<'a>(&'a self, id: u64, msg: Value, timeout: Duration) -> BoxFuture<'a, Result<Value>> {
        Box::pin(async move {
            let method = msg["method"].as_str().unwrap_or("?").to_string();
            match tokio::time::timeout(timeout, self.request_inner(id, msg)).await {
                Ok(r) => r,
                Err(_) => Err(McpError::Timeout { method, secs: timeout.as_secs_f64() }.into()),
            }
        })
    }

    fn notify<'a>(&'a self, msg: Value) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let _ = self.post(&msg).await?;
            Ok(())
        })
    }

    fn set_protocol_version(&self, v: &str) {
        *self.protocol.lock().unwrap() = Some(v.to_string());
    }
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// A connected, initialized MCP client.
pub struct McpClient {
    name: String,
    transport: Box<dyn RpcTransport>,
    next_id: AtomicU64,
    timeout: Duration,
    protocol_version: String,
    server_info: Value,
    capabilities: Value,
    instructions: Option<String>,
}

impl std::fmt::Debug for McpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpClient")
            .field("name", &self.name)
            .field("protocol_version", &self.protocol_version)
            .field("server_info", &self.server_info)
            .finish()
    }
}

impl McpClient {
    /// Connect to a server per its config and perform the initialize handshake.
    pub async fn connect(cfg: &McpServerConfig) -> Result<McpClient> {
        let timeout = Duration::from_secs(cfg.timeout_secs.max(1));
        match &cfg.transport {
            McpTransport::Stdio { command, args, env } => {
                let mut cmd = tokio::process::Command::new(command);
                cmd.args(args)
                    .envs(env)
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .kill_on_drop(true);
                let mut child =
                    cmd.spawn().with_context(|| format!("failed to spawn MCP server {:?} ({command})", cfg.name))?;
                let stdin = child.stdin.take().ok_or_else(|| anyhow!("no stdin"))?;
                let stdout = child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?;
                if let Some(stderr) = child.stderr.take() {
                    let server = cfg.name.clone();
                    tokio::spawn(async move {
                        let mut lines = BufReader::new(stderr).lines();
                        while let Ok(Some(line)) = lines.next_line().await {
                            tracing::debug!(server = %server, "mcp stderr: {line}");
                        }
                    });
                }
                let t = StdioTransport::new(cfg.name.clone(), stdout, stdin, Some(child));
                Self::initialize(cfg.name.clone(), Box::new(t), timeout).await
            }
            McpTransport::Http { url, api_key, headers } => {
                let mut eff_headers = headers.clone();
                let key_raw = api_key.trim();
                if !key_raw.is_empty() && !eff_headers.keys().any(|k| k.eq_ignore_ascii_case("authorization")) {
                    let resolved = if let Some(var) = key_raw.strip_prefix("env:") {
                        let var = var.trim();
                        std::env::var(var)
                            .ok()
                            .filter(|v| !v.trim().is_empty())
                            .with_context(|| format!("MCP server {:?}: env var {var:?} is unset or empty", cfg.name))?
                    } else {
                        key_raw.to_string()
                    };
                    let val = if resolved.starts_with("Bearer ") || resolved.starts_with("bearer ") {
                        resolved
                    } else {
                        format!("Bearer {resolved}")
                    };
                    eff_headers.insert("Authorization".into(), val);
                }
                let client = reqwest::Client::builder().build()?;
                let t = HttpTransport {
                    client,
                    url: url.clone(),
                    headers: eff_headers,
                    session: Mutex::new(None),
                    protocol: Mutex::new(None),
                };
                Self::initialize(cfg.name.clone(), Box::new(t), timeout).await
            }
        }
    }

    /// Speak the stdio transport over arbitrary streams (useful for in-process servers and tests).
    pub async fn from_streams<R, W>(
        name: impl Into<String>,
        reader: R,
        writer: W,
        timeout: Duration,
    ) -> Result<McpClient>
    where
        R: AsyncRead + Send + Unpin + 'static,
        W: AsyncWrite + Send + Unpin + 'static,
    {
        let name = name.into();
        let t = StdioTransport::new(name.clone(), reader, writer, None);
        Self::initialize(name, Box::new(t), timeout).await
    }

    async fn initialize(name: String, transport: Box<dyn RpcTransport>, timeout: Duration) -> Result<McpClient> {
        let mut client = McpClient {
            name,
            transport,
            next_id: AtomicU64::new(1),
            timeout,
            protocol_version: PROTOCOL_VERSION.to_string(),
            server_info: Value::Null,
            capabilities: Value::Null,
            instructions: None,
        };
        let res = client
            .request(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "tuerillm", "version": env!("CARGO_PKG_VERSION")},
                }),
            )
            .await
            .with_context(|| format!("MCP initialize failed for {:?}", client.name))?;
        let version = res.get("protocolVersion").and_then(Value::as_str).unwrap_or(PROTOCOL_VERSION).to_string();
        if !SUPPORTED_PROTOCOL_VERSIONS.contains(&version.as_str()) {
            tracing::warn!(server = %client.name, "MCP server answered unknown protocol version {version}; continuing");
        } else if version != PROTOCOL_VERSION {
            tracing::info!(server = %client.name, "MCP server negotiated older protocol version {version}");
        }
        client.transport.set_protocol_version(&version);
        client.protocol_version = version;
        client.server_info = res.get("serverInfo").cloned().unwrap_or(Value::Null);
        client.capabilities = res.get("capabilities").cloned().unwrap_or(Value::Null);
        client.instructions = res.get("instructions").and_then(Value::as_str).map(str::to_string);
        client.notify("notifications/initialized", None).await?;
        Ok(client)
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    /// Negotiated protocol version.
    pub fn protocol_version(&self) -> &str {
        &self.protocol_version
    }
    pub fn server_info(&self) -> &Value {
        &self.server_info
    }
    pub fn capabilities(&self) -> &Value {
        &self.capabilities
    }
    pub fn instructions(&self) -> Option<&str> {
        self.instructions.as_deref()
    }

    /// Send a JSON-RPC request and return its `result` (JSON-RPC errors become [`McpError::Rpc`]).
    pub async fn request(&self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let resp = self.transport.request(id, msg, self.timeout).await?;
        if let Some(err) = resp.get("error") {
            return Err(McpError::Rpc {
                code: err.get("code").and_then(Value::as_i64).unwrap_or(0),
                message: err.get("message").and_then(Value::as_str).unwrap_or("").to_string(),
                data: err.get("data").cloned(),
            }
            .into());
        }
        Ok(resp.get("result").cloned().unwrap_or(Value::Null))
    }

    /// Send a JSON-RPC notification.
    pub async fn notify(&self, method: &str, params: Option<Value>) -> Result<()> {
        let mut msg = json!({"jsonrpc": "2.0", "method": method});
        if let Some(p) = params {
            msg["params"] = p;
        }
        self.transport.notify(msg).await
    }

    /// `tools/list`, following `nextCursor` pagination.
    pub async fn list_tools(&self) -> Result<Vec<ToolDef>> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..1000 {
            let params = match &cursor {
                Some(c) => json!({"cursor": c}),
                None => json!({}),
            };
            let res = self.request("tools/list", params).await?;
            if let Some(tools) = res.get("tools").and_then(Value::as_array) {
                for t in tools {
                    let Some(name) = t.get("name").and_then(Value::as_str) else { continue };
                    let description = t
                        .get("description")
                        .and_then(Value::as_str)
                        .or_else(|| t.get("title").and_then(Value::as_str))
                        .map(str::to_string);
                    let parameters = t
                        .get("inputSchema")
                        .filter(|v| v.is_object())
                        .cloned()
                        .unwrap_or_else(|| json!({"type":"object","properties":{}}));
                    out.push(ToolDef { name: name.to_string(), description, parameters });
                }
            }
            match res.get("nextCursor").and_then(Value::as_str) {
                Some(c) if !c.is_empty() && cursor.as_deref() != Some(c) => cursor = Some(c.to_string()),
                _ => return Ok(out),
            }
        }
        Ok(out)
    }

    /// `tools/call`. Text content items are joined with newlines; other items are summarized.
    pub async fn call_tool(&self, name: &str, args: Value) -> Result<ToolOutput> {
        let args = if args.is_null() { json!({}) } else { args };
        let res = self.request("tools/call", json!({"name": name, "arguments": args})).await?;
        Ok(tool_result_to_output(&res))
    }
}

fn tool_result_to_output(res: &Value) -> ToolOutput {
    let mut parts: Vec<String> = Vec::new();
    if let Some(items) = res.get("content").and_then(Value::as_array) {
        for item in items {
            let ty = item.get("type").and_then(Value::as_str).unwrap_or("");
            let s = |k: &str| item.get(k).and_then(Value::as_str).unwrap_or("?").to_string();
            parts.push(match ty {
                "text" => s("text"),
                "image" | "audio" => format!("[{ty}: {}]", s("mimeType")),
                "resource" => {
                    let r = item.get("resource").cloned().unwrap_or(Value::Null);
                    match r.get("text").and_then(Value::as_str) {
                        Some(t) => t.to_string(),
                        None => format!("[resource: {}]", r.get("uri").and_then(Value::as_str).unwrap_or("?")),
                    }
                }
                "resource_link" => format!("[resource_link: {}]", s("uri")),
                other => format!("[{other}]"),
            });
        }
    }
    if parts.is_empty() {
        if let Some(sc) = res.get("structuredContent") {
            parts.push(sc.to_string());
        }
    }
    ToolOutput { content: parts.join("\n"), is_error: res.get("isError").and_then(Value::as_bool).unwrap_or(false) }
}

// ---------------------------------------------------------------------------
// Hub
// ---------------------------------------------------------------------------

/// Many MCP clients behind one [`ToolInvoker`], tools namespaced `"{server}__{tool}"`.
#[derive(Default)]
pub struct McpHub {
    clients: Vec<Arc<McpClient>>,
    /// (server name, tool def with the server's original tool name)
    tools: RwLock<Vec<(String, ToolDef)>>,
}

impl McpHub {
    /// Connect to all enabled servers concurrently. Failures are logged and skipped.
    pub async fn start(configs: Vec<McpServerConfig>) -> McpHub {
        let futs = configs.into_iter().filter(|c| c.enabled).map(|cfg| async move {
            match McpClient::connect(&cfg).await {
                Ok(c) => {
                    tracing::info!(server = %cfg.name, version = %c.protocol_version(), "MCP server connected");
                    Some(c)
                }
                Err(e) => {
                    tracing::warn!(server = %cfg.name, "MCP server failed to start, skipping: {e:#}");
                    None
                }
            }
        });
        let clients = futures_util::future::join_all(futs).await.into_iter().flatten().collect();
        Self::with_clients(clients).await
    }

    /// Build a hub from already-connected clients and list their tools.
    pub async fn with_clients(clients: Vec<McpClient>) -> McpHub {
        let mut seen = std::collections::HashSet::new();
        let mut kept = Vec::new();
        for c in clients {
            if seen.insert(c.name.clone()) {
                kept.push(Arc::new(c));
            } else {
                tracing::warn!(server = %c.name, "duplicate MCP server name, skipping");
            }
        }
        let hub = McpHub { clients: kept, tools: RwLock::new(Vec::new()) };
        hub.refresh().await;
        hub
    }

    /// Names of connected servers.
    pub fn servers(&self) -> Vec<String> {
        self.clients.iter().map(|c| c.name.clone()).collect()
    }

    pub fn client(&self, server: &str) -> Option<&Arc<McpClient>> {
        self.clients.iter().find(|c| c.name == server)
    }

    /// Re-list tools on every server (a server that fails to list contributes no tools).
    pub async fn refresh(&self) {
        let futs = self.clients.iter().map(|c| async move {
            match c.list_tools().await {
                Ok(t) => t.into_iter().map(|t| (c.name.clone(), t)).collect::<Vec<_>>(),
                Err(e) => {
                    tracing::warn!(server = %c.name, "MCP tools/list failed: {e:#}");
                    Vec::new()
                }
            }
        });
        let all: Vec<_> = futures_util::future::join_all(futs).await.into_iter().flatten().collect();
        *self.tools.write().unwrap() = all;
    }

    fn route<'a>(&self, name: &'a str) -> Option<(Arc<McpClient>, &'a str)> {
        self.clients
            .iter()
            .filter_map(|c| {
                let rest = name.strip_prefix(c.name.as_str())?.strip_prefix(NAMESPACE_SEP)?;
                Some((c, rest))
            })
            .max_by_key(|(c, _)| c.name.len())
            .map(|(c, rest)| (c.clone(), rest))
    }
}

impl ToolInvoker for McpHub {
    fn call<'a>(&'a self, name: &'a str, args: Value) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let (client, tool) = self.route(name).ok_or_else(|| anyhow!("unknown tool {name:?}"))?;
            client.call_tool(tool, args).await
        })
    }

    fn tools(&self) -> Vec<ToolDef> {
        self.tools
            .read()
            .unwrap()
            .iter()
            .map(|(server, t)| ToolDef { name: format!("{server}{NAMESPACE_SEP}{}", t.name), ..t.clone() })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;

    /// A fake MCP server speaking newline-delimited JSON-RPC.
    async fn fake_server<S: AsyncRead + AsyncWrite + Unpin>(stream: S, version: &'static str) {
        let (r, mut w) = tokio::io::split(stream);
        let mut lines = BufReader::new(r).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let msg: Value = serde_json::from_str(&line).unwrap();
            let Some(id) = msg.get("id").cloned() else { continue };
            if msg.get("method").is_none() {
                continue; // a response from the client (e.g. to our ping)
            }
            let method = msg["method"].as_str().unwrap().to_string();
            let params = msg["params"].clone();
            let result = match method.as_str() {
                "initialize" => {
                    // notifications and a server->client ping before the reply must be tolerated
                    let pre = json!({"jsonrpc":"2.0","method":"notifications/message","params":{"level":"info"}});
                    let ping = json!({"jsonrpc":"2.0","id":"srv-1","method":"ping"});
                    w.write_all(format!("{pre}\n{ping}\n").as_bytes()).await.unwrap();
                    json!({"protocolVersion": version, "capabilities":{"tools":{}},
                           "serverInfo":{"name":"fake","version":"0"}})
                }
                "tools/list" => match params.get("cursor").and_then(Value::as_str) {
                    None => json!({"tools":[{"name":"echo","description":"Echo text",
                        "inputSchema":{"type":"object","properties":{"text":{"type":"string"}}}}],
                        "nextCursor":"p2"}),
                    Some("p2") => json!({"tools":[{"name":"fail"},{"name":"img"}]}),
                    Some(_) => json!({"tools":[]}),
                },
                "tools/call" => match params["name"].as_str().unwrap() {
                    "echo" => json!({"content":[{"type":"text","text":params["arguments"]["text"]},
                                                {"type":"text","text":"done"}]}),
                    "fail" => json!({"content":[{"type":"text","text":"boom"}],"isError":true}),
                    "img" => json!({"content":[{"type":"image","data":"AAAA","mimeType":"image/png"},
                                               {"type":"text","text":"caption"}]}),
                    "slow" => continue,
                    _ => {
                        let e = json!({"jsonrpc":"2.0","id":id,"error":{"code":-32602,"message":"unknown tool"}});
                        w.write_all(format!("{e}\n").as_bytes()).await.unwrap();
                        continue;
                    }
                },
                _ => json!({}),
            };
            let resp = json!({"jsonrpc":"2.0","id":id,"result":result});
            w.write_all(format!("{resp}\n").as_bytes()).await.unwrap();
        }
    }

    async fn fake_client(name: &str, version: &'static str, timeout: Duration) -> McpClient {
        let (client_side, server_side) = tokio::io::duplex(64 * 1024);
        tokio::spawn(fake_server(server_side, version));
        let (r, w) = tokio::io::split(client_side);
        McpClient::from_streams(name, r, w, timeout).await.unwrap()
    }

    #[test]
    fn config_toml_and_json() {
        #[derive(Deserialize)]
        struct Root {
            mcp: Vec<McpServerConfig>,
        }
        let root: Root = toml::from_str(
            r#"
            [[mcp]]
            name = "fs"
            type = "stdio"
            command = "mcp-fs"
            args = ["/data"]

            [[mcp]]
            name = "web"
            type = "http"
            url = "http://localhost:9000/mcp"
            headers = { Authorization = "Bearer x" }
            enabled = false
            timeout_secs = 5
            "#,
        )
        .unwrap();
        assert_eq!(root.mcp[0].name, "fs");
        assert!(root.mcp[0].enabled);
        assert_eq!(root.mcp[0].timeout_secs, 60);
        assert_eq!(
            root.mcp[0].transport,
            McpTransport::Stdio { command: "mcp-fs".into(), args: vec!["/data".into()], env: BTreeMap::new() }
        );
        assert!(!root.mcp[1].enabled);
        assert_eq!(root.mcp[1].timeout_secs, 5);
        assert!(
            matches!(&root.mcp[1].transport, McpTransport::Http { headers, .. } if headers["Authorization"] == "Bearer x")
        );
        let j = serde_json::to_value(&root.mcp[0]).unwrap();
        assert_eq!(j["type"], "stdio");
        assert_eq!(serde_json::from_value::<McpServerConfig>(j).unwrap(), root.mcp[0]);
    }

    #[tokio::test]
    async fn stdio_client_end_to_end() {
        let c = fake_client("fake", "2025-06-18", Duration::from_secs(5)).await;
        assert_eq!(c.protocol_version(), "2025-06-18");
        assert_eq!(c.server_info()["name"], "fake");

        let tools = c.list_tools().await.unwrap();
        let names: Vec<_> = tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["echo", "fail", "img"]);
        assert_eq!(tools[0].parameters["properties"]["text"]["type"], "string");
        assert_eq!(tools[0].description.as_deref(), Some("Echo text"));
        assert_eq!(tools[1].parameters["type"], "object");

        let out = c.call_tool("echo", json!({"text":"hi"})).await.unwrap();
        assert_eq!(out, ToolOutput::ok("hi\ndone"));
        let out = c.call_tool("fail", json!({})).await.unwrap();
        assert_eq!(out, ToolOutput::error("boom"));
        let out = c.call_tool("img", Value::Null).await.unwrap();
        assert_eq!(out.content, "[image: image/png]\ncaption");

        let err = c.call_tool("nope", json!({})).await.unwrap_err();
        assert!(matches!(err.downcast_ref::<McpError>(), Some(McpError::Rpc { code: -32602, .. })));
    }

    #[tokio::test]
    async fn stdio_old_version_and_timeout() {
        let c = fake_client("old", "2024-11-05", Duration::from_millis(200)).await;
        assert_eq!(c.protocol_version(), "2024-11-05");
        let err = c.call_tool("slow", json!({})).await.unwrap_err();
        assert!(matches!(err.downcast_ref::<McpError>(), Some(McpError::Timeout { .. })), "{err:#}");
        // the client still works after a timed-out request
        assert_eq!(c.call_tool("echo", json!({"text":"x"})).await.unwrap().content, "x\ndone");
    }

    async fn read_http_request(sock: &mut tokio::net::TcpStream) -> Option<(String, Value)> {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break p + 4;
            }
            let n = sock.read(&mut tmp).await.ok()?;
            if n == 0 {
                return None;
            }
            buf.extend_from_slice(&tmp[..n]);
        };
        let head = String::from_utf8_lossy(&buf[..header_end]).to_ascii_lowercase();
        let len: usize = head
            .lines()
            .find_map(|l| l.strip_prefix("content-length:"))
            .map(|v| v.trim().parse().unwrap())
            .unwrap_or(0);
        while buf.len() < header_end + len {
            let n = sock.read(&mut tmp).await.ok()?;
            if n == 0 {
                return None;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        let body = serde_json::from_slice(&buf[header_end..header_end + len]).ok()?;
        Some((head, body))
    }

    #[tokio::test]
    async fn http_transport_json_and_sse() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (mut sock, _) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let Some((head, msg)) = read_http_request(&mut sock).await else { return };
                    assert!(head.contains("accept: application/json, text/event-stream"));
                    assert!(
                        head.contains("authorization: bearer sk-mcp-client-test"),
                        "expected Bearer api_key header, got:\n{head}"
                    );
                    let method = msg["method"].as_str().unwrap_or("").to_string();
                    let resp = if method == "initialize" {
                        let body = json!({"jsonrpc":"2.0","id":msg["id"],"result":{
                            "protocolVersion":"2025-03-26","capabilities":{},"serverInfo":{"name":"httpfake"}}})
                        .to_string();
                        format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
                    } else if !head.contains("mcp-session-id: sess-1")
                        || !head.contains("mcp-protocol-version: 2025-03-26")
                    {
                        "HTTP/1.1 400 Bad Request\r\nContent-Length: 10\r\nConnection: close\r\n\r\nno session"
                            .to_string()
                    } else if msg.get("id").is_none() {
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                    } else {
                        let result = if method == "tools/list" {
                            json!({"tools":[{"name":"search","inputSchema":{"type":"object"}}]})
                        } else {
                            json!({"content":[{"type":"text","text":format!("found {}", msg["params"]["arguments"]["q"])}]})
                        };
                        let note = json!({"jsonrpc":"2.0","method":"notifications/progress","params":{}});
                        let other = json!({"jsonrpc":"2.0","id":9999,"result":{}});
                        let reply = json!({"jsonrpc":"2.0","id":msg["id"],"result":result});
                        format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\nevent: message\r\ndata: {note}\r\n\r\n: comment\nid: 1\ndata: {other}\n\nevent: message\ndata: {reply}\n\n")
                    };
                    sock.write_all(resp.as_bytes()).await.unwrap();
                    let _ = sock.shutdown().await;
                });
            }
        });

        let cfg = McpServerConfig {
            name: "web".into(),
            transport: McpTransport::Http {
                url: format!("http://{addr}/mcp"),
                api_key: "sk-mcp-client-test".into(),
                headers: BTreeMap::new(),
            },
            enabled: true,
            timeout_secs: 5,
        };
        let c = McpClient::connect(&cfg).await.unwrap();
        assert_eq!(c.protocol_version(), "2025-03-26");
        let tools = c.list_tools().await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "search");
        let out = c.call_tool("search", json!({"q":"rust"})).await.unwrap();
        assert_eq!(out, ToolOutput::ok("found \"rust\""));
    }

    #[test]
    fn sse_parser_handles_split_chunks() {
        let mut p = SseParser::default();
        assert!(p.push(b"data: {\"a\"").is_empty());
        assert!(p.push(b":1}\r\n").is_empty());
        assert_eq!(p.push(b"\r\ndata: x\ndata: y\n"), vec!["{\"a\":1}".to_string()]);
        assert_eq!(p.finish(), vec!["x\ny".to_string()]);
    }

    #[tokio::test]
    async fn hub_namespacing_and_failed_server_skipped() {
        let hub = McpHub::start(vec![
            McpServerConfig {
                name: "broken".into(),
                transport: McpTransport::Stdio {
                    command: "/nonexistent/tllm-no-such-mcp-server".into(),
                    args: vec![],
                    env: BTreeMap::new(),
                },
                enabled: true,
                timeout_secs: 2,
            },
            McpServerConfig {
                name: "off".into(),
                transport: McpTransport::Http {
                    url: "http://127.0.0.1:1/".into(),
                    api_key: String::new(),
                    headers: BTreeMap::new(),
                },
                enabled: false,
                timeout_secs: 2,
            },
        ])
        .await;
        assert!(hub.servers().is_empty());
        assert!(hub.tools().is_empty());

        let a = fake_client("fs", "2025-06-18", Duration::from_secs(5)).await;
        let b = fake_client("fs__x", "2025-06-18", Duration::from_secs(5)).await;
        let hub = McpHub::with_clients(vec![a, b]).await;
        let names: Vec<String> = hub.tools().into_iter().map(|t| t.name).collect();
        assert!(names.iter().any(|i| i == "fs__echo"));
        assert!(names.iter().any(|i| i == "fs__x__img"));
        assert_eq!(names.len(), 6);
        let out = hub.call("fs__echo", json!({"text":"routed"})).await.unwrap();
        assert_eq!(out.content, "routed\ndone");
        let out = hub.call("fs__x__fail", json!({})).await.unwrap();
        assert!(out.is_error);
        assert!(hub.call("zz__echo", json!({})).await.is_err());
        hub.refresh().await;
        assert_eq!(hub.tools().len(), 6);
    }
}
