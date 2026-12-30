//! tllm-hub: pull GGUF models from the Hugging Face Hub (or a compatible mirror).
//!
//! * [`ModelRef`] parses `owner/repo[@rev][:quant]`, `hf.co/...` and explicit-file references.
//! * [`Hub::resolve`] groups a repo's GGUF files into quant variants (split shards, Unsloth
//!   `UD-` layouts), applies a quality floor, and picks the vision projector and draft model.
//! * [`Hub::pull`] downloads concurrently with HTTP Range resume, on-the-fly SHA-256
//!   verification against the LFS oid, retries with backoff and atomic renames.

mod download;
mod local;
mod model_ref;
mod select;

pub use local::{Manifest, ManifestFile};
pub use model_ref::ModelRef;
pub use select::{is_low_bit, quant_bits, quant_tag, DEFAULT_PREFERENCE};

use futures_util::{StreamExt, TryStreamExt};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Crate result type.
pub type Result<T, E = HubError> = std::result::Result<T, E>;

/// Errors from hub operations. Never contains the access token.
#[derive(Debug, thiserror::Error)]
pub enum HubError {
    #[error("invalid model reference `{input}`: {reason}")]
    InvalidRef { input: String, reason: String },
    #[error("unsafe path in repository listing: `{0}`")]
    InvalidPath(String),
    #[error("HTTP error: {msg}")]
    Http { msg: String, transient: bool },
    #[error("HTTP {status} for {url}{hint}")]
    Status { status: u16, url: String, hint: &'static str },
    #[error("not found: {0}")]
    NotFound(String),
    #[error("quant `{requested}` is not available; available variants: {}", .available.join(", "))]
    NoVariant { requested: String, available: Vec<String> },
    #[error(
        "quant `{quant}` is below the quality floor (1-3 bit quants are refused; set allow_low_bit to override). Allowed variants: {}",
        if .allowed.is_empty() { "none".to_string() } else { .allowed.join(", ") }
    )]
    LowBit { quant: String, allowed: Vec<String> },
    #[error("sha256 mismatch for {file}: expected {expected}, got {actual}")]
    Checksum { file: String, expected: String, actual: String },
    #[error("size mismatch for {file}: expected {expected} bytes, got {actual}")]
    Size { file: String, expected: u64, actual: u64 },
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

impl HubError {
    fn from_reqwest(e: reqwest::Error) -> Self {
        let transient = e.is_timeout() || e.is_connect() || e.is_request() || e.is_body() || e.is_decode();
        HubError::Http { msg: e.to_string(), transient }
    }

    fn status(status: u16, url: &str) -> Self {
        let hint = match status {
            401 | 403 => " (gated or private repo? set HF_TOKEN and accept the license on the Hub)",
            404 => " (check repo name, revision and file path)",
            429 => " (rate limited)",
            _ => "",
        };
        HubError::Status { status, url: url.to_string(), hint }
    }

    /// Whether retrying may help (5xx, 408/429, connection/timeouts, truncated bodies).
    pub fn is_transient(&self) -> bool {
        match self {
            HubError::Http { transient, .. } => *transient,
            HubError::Status { status, .. } => *status >= 500 || *status == 408 || *status == 429,
            HubError::Io(e) => matches!(
                e.kind(),
                std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::TimedOut
                    | std::io::ErrorKind::Interrupted
            ),
            _ => false,
        }
    }
}

/// Hub client configuration.
#[derive(Clone)]
pub struct HubConfig {
    /// Hub endpoint (default `https://huggingface.co`, or `HF_ENDPOINT`); override for mirrors.
    pub endpoint: String,
    /// Access token (default: `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`).
    pub token: Option<String>,
    /// Model cache root (default: `TLLM_MODELS`, else `$HOME/.tuerillm/models`).
    pub cache_dir: PathBuf,
    /// Permit 1–3-bit quants.
    pub allow_low_bit: bool,
    /// Parallel file downloads (default 4).
    pub concurrency: usize,
}

fn env_nonempty(k: &str) -> Option<String> {
    std::env::var(k).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

impl Default for HubConfig {
    fn default() -> Self {
        let cache_dir = env_nonempty("TLLM_MODELS").map(PathBuf::from).unwrap_or_else(|| {
            env_nonempty("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."))
                .join(".tuerillm")
                .join("models")
        });
        Self {
            endpoint: env_nonempty("HF_ENDPOINT").unwrap_or_else(|| "https://huggingface.co".into()),
            token: env_nonempty("HF_TOKEN").or_else(|| env_nonempty("HUGGING_FACE_HUB_TOKEN")),
            cache_dir,
            allow_low_bit: false,
            concurrency: 4,
        }
    }
}

impl fmt::Debug for HubConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HubConfig")
            .field("endpoint", &self.endpoint)
            .field("token", &self.token.as_ref().map(|_| "<redacted>"))
            .field("cache_dir", &self.cache_dir)
            .field("allow_low_bit", &self.allow_low_bit)
            .field("concurrency", &self.concurrency)
            .finish()
    }
}

/// A file in a remote repository.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteFile {
    pub path: String,
    pub size: u64,
    /// LFS sha256 (hex, lowercase) when the file is stored in LFS.
    pub sha256: Option<String>,
}

/// The concrete set of files a [`ModelRef`] resolves to.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Resolved {
    pub model_ref: ModelRef,
    /// Selected quant tag.
    pub quant: String,
    /// All shards of the selected variant, in order.
    pub files: Vec<RemoteFile>,
    /// Vision projector, if the repo has one.
    pub mmproj: Option<RemoteFile>,
    /// Speculative-decoding draft (MTP head preferred, then DFlash draft model).
    pub draft: Option<RemoteFile>,
    /// All quant tags available in the repo (best first).
    pub variants: Vec<String>,
}

impl Resolved {
    /// Total bytes of all files that a pull would fetch.
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().chain(self.mmproj.iter()).chain(self.draft.iter()).map(|f| f.size).sum()
    }
}

/// A model repository matched by [`Hub::search`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    /// `owner/repo`.
    pub repo: String,
    pub downloads: u64,
    pub likes: u64,
    /// Whether the repo is gated (needs a token and an accepted license).
    pub gated: bool,
    /// Last-modified timestamp (ISO 8601), if the Hub reported one.
    pub updated: Option<String>,
}

/// Subset of a Hub `/api/models` entry.
#[derive(Deserialize)]
struct ApiModel {
    id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(default)]
    gated: serde_json::Value,
    #[serde(default, rename = "lastModified")]
    last_modified: Option<String>,
}

/// Download progress for one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Progress {
    pub file: String,
    pub downloaded: u64,
    pub total: u64,
}

/// A model present in the local cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalModel {
    pub model_ref: String,
    pub quant: String,
    /// First shard (pass this to the GGUF loader).
    pub main: PathBuf,
    pub files: Vec<PathBuf>,
    pub mmproj: Option<PathBuf>,
    pub draft: Option<PathBuf>,
    pub total_bytes: u64,
}

#[derive(Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<TreeLfs>,
}

#[derive(Deserialize)]
struct TreeLfs {
    oid: String,
    #[serde(default)]
    size: Option<u64>,
}

/// Parse `Link: <url>; rel="next"`.
fn next_link(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers.get_all(reqwest::header::LINK).iter().filter_map(|v| v.to_str().ok()).flat_map(|v| v.split(',')).find_map(
        |part| {
            let mut it = part.split(';');
            let url = it.next()?.trim();
            let is_next = it.any(|p| {
                let p = p.trim().replace(' ', "");
                p == "rel=\"next\"" || p == "rel=next"
            });
            (is_next && url.starts_with('<') && url.ends_with('>')).then(|| url[1..url.len() - 1].to_string())
        },
    )
}

/// Hugging Face Hub client.
pub struct Hub {
    cfg: HubConfig,
    client: reqwest::Client,
}

impl fmt::Debug for Hub {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hub").field("cfg", &self.cfg).finish()
    }
}

impl Hub {
    pub fn new(mut cfg: HubConfig) -> Result<Hub> {
        cfg.concurrency = cfg.concurrency.max(1);
        cfg.token = cfg.token.map(|t| t.trim().to_string()).filter(|t| !t.is_empty());
        let client = reqwest::Client::builder()
            .user_agent(concat!("tuerillm/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_secs(120))
            .tcp_keepalive(Duration::from_secs(30))
            .build()
            .map_err(HubError::from_reqwest)?;
        Ok(Hub { cfg, client })
    }

    pub fn config(&self) -> &HubConfig {
        &self.cfg
    }

    fn endpoint(&self) -> &str {
        self.cfg.endpoint.trim_end_matches('/')
    }

    fn authed(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.cfg.token {
            Some(t) => rb.bearer_auth(t),
            None => rb,
        }
    }

    /// Local directory for a repo revision: `cache_dir/<owner>/<repo>/<revision>`.
    pub fn model_dir(&self, repo: &str, revision: &str) -> PathBuf {
        let mut p = self.cfg.cache_dir.clone();
        for seg in repo.split('/') {
            p.push(seg);
        }
        p.push(revision.replace(['/', '\\'], "_"));
        p
    }

    async fn get_with_retry(&self, url: &str) -> Result<reqwest::Response> {
        let mut attempt = 0u32;
        loop {
            let e = match self.authed(self.client.get(url)).send().await {
                Ok(r) if r.status().is_success() => return Ok(r),
                Ok(r) => HubError::status(r.status().as_u16(), url),
                Err(e) => HubError::from_reqwest(e),
            };
            if !e.is_transient() || attempt + 1 >= download::MAX_ATTEMPTS {
                return Err(e);
            }
            attempt += 1;
            tracing::warn!(attempt, error = %e, "transient hub API error; retrying");
            tokio::time::sleep(download::backoff(attempt)).await;
        }
    }

    /// List every file in `repo` at `revision` (recursive, follows pagination).
    pub async fn list_remote(&self, repo: &str, revision: &str) -> Result<Vec<RemoteFile>> {
        let mut url = format!(
            "{}/api/models/{}/tree/{}?recursive=true",
            self.endpoint(),
            repo,
            download::encode_segment(revision)
        );
        let mut out = Vec::new();
        for _ in 0..10_000 {
            let resp = self.get_with_retry(&url).await?;
            let next = next_link(resp.headers());
            let entries: Vec<TreeEntry> = resp.json().await.map_err(HubError::from_reqwest)?;
            out.extend(entries.into_iter().filter(|e| e.kind == "file").map(|e| {
                let (size, sha256) = match e.lfs {
                    Some(l) => (
                        l.size.unwrap_or(e.size),
                        Some(l.oid.strip_prefix("sha256:").unwrap_or(&l.oid).to_ascii_lowercase()),
                    ),
                    None => (e.size, None),
                };
                RemoteFile { path: e.path, size, sha256 }
            }));
            match next {
                Some(n) if n.starts_with('/') => url = format!("{}{}", self.endpoint(), n),
                Some(n) => url = n,
                None => return Ok(out),
            }
        }
        Ok(out)
    }

    /// Search the Hub for GGUF model repositories matching `query`, most-downloaded first.
    pub async fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchHit>> {
        self.search_filtered(query, Some("gguf"), limit).await
    }

    /// Search the Hub across any format or Hugging Face `pipeline_tag` / library filter
    /// (pass `None` for all formats: GGUF, Safetensors, ONNX, STT, TTS, Music, Video, Omni, BERT).
    pub async fn search_filtered(&self, query: &str, filter: Option<&str>, limit: usize) -> Result<Vec<SearchHit>> {
        let limit = limit.clamp(1, 100).to_string();
        let mut params = vec![("search", query), ("sort", "downloads"), ("direction", "-1"), ("limit", &limit)];
        if let Some(f) = filter.filter(|s| !s.is_empty() && *s != "all") {
            params.push(("filter", f));
        }
        let url = reqwest::Url::parse_with_params(&format!("{}/api/models", self.endpoint()), &params)
            .map_err(|e| HubError::Http { msg: e.to_string(), transient: false })?;
        let resp = self.get_with_retry(url.as_str()).await?;
        let raw: Vec<ApiModel> = resp.json().await.map_err(HubError::from_reqwest)?;
        Ok(raw
            .into_iter()
            .map(|m| SearchHit {
                repo: m.id,
                downloads: m.downloads,
                likes: m.likes,
                // `gated` is `false` or a string ("auto"/"manual").
                gated: matches!(m.gated, serde_json::Value::String(_)),
                updated: m.last_modified,
            })
            .collect())
    }

    /// Resolve a reference to concrete files (shards, mmproj, draft).
    pub async fn resolve(&self, r: &ModelRef) -> Result<Resolved> {
        let files = self.list_remote(&r.repo, &r.revision).await?;
        let small = self.prefer_small_ngram(&files);
        select::resolve_listing_ex(r, &files, self.cfg.allow_low_bit, small)
    }

    /// True when the (large) BF16 n-gram table should be swapped for Q8_0: `TLLM_NGRAM=q8` or
    /// less than ~60 GiB free in the cache dir (the BF16 table alone is 41 GB). `TLLM_NGRAM=bf16` forces BF16.
    fn prefer_small_ngram(&self, files: &[RemoteFile]) -> bool {
        if !files.iter().any(|f| select::basename(&f.path).contains("-ngram-")) {
            return false;
        }
        match env_nonempty("TLLM_NGRAM").map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("q8" | "q8_0") => return true,
            Some("bf16") => return false,
            _ => {}
        }
        let mut probe = self.cfg.cache_dir.clone();
        while !probe.exists() && probe.pop() {}
        match free_bytes(&probe) {
            Some(free) => free < 60 * (1u64 << 30),
            None => false,
        }
    }

    /// Resolve and download a model; returns the local copy.
    pub async fn pull(&self, r: &ModelRef, progress: impl Fn(Progress) + Send + Sync) -> Result<LocalModel> {
        let resolved = self.resolve(r).await?;
        self.pull_resolved(&resolved, progress).await
    }

    /// Download an already-resolved model.
    pub async fn pull_resolved(
        &self,
        resolved: &Resolved,
        progress: impl Fn(Progress) + Send + Sync,
    ) -> Result<LocalModel> {
        let r = &resolved.model_ref;
        let dir = self.model_dir(&r.repo, &r.revision);
        tokio::fs::create_dir_all(&dir).await?;
        let todo: Vec<RemoteFile> =
            resolved.files.iter().chain(resolved.mmproj.iter()).chain(resolved.draft.iter()).cloned().collect();
        tracing::info!(
            model = %r,
            quant = %resolved.quant,
            files = todo.len(),
            bytes = resolved.total_bytes(),
            "pulling"
        );
        let progress: &(dyn Fn(Progress) + Send + Sync) = &progress;
        let dir_ref = &dir;
        let _paths: Vec<PathBuf> = futures_util::stream::iter(
            todo.into_iter().map(|f| async move { self.fetch_file(&r.repo, &r.revision, &f, dir_ref, progress).await }),
        )
        .buffered(self.cfg.concurrency)
        .try_collect()
        .await?;

        link_ngram_shard(&dir, resolved)?;
        let mut canon = r.clone();
        if canon.file.is_none() {
            canon.quant = Some(resolved.quant.clone());
        }
        let mf = |f: &RemoteFile| ManifestFile { path: f.path.clone(), size: f.size, sha256: f.sha256.clone() };
        let manifest = Manifest {
            model_ref: canon.to_string(),
            repo: r.repo.clone(),
            revision: r.revision.clone(),
            quant: resolved.quant.clone(),
            files: resolved.files.iter().map(mf).collect(),
            mmproj: resolved.mmproj.as_ref().map(mf),
            draft: resolved.draft.as_ref().map(mf),
            pulled_at: SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        };
        local::write_manifest(&dir, &manifest)?;
        manifest.to_local(&dir)
    }
}

/// Free bytes on the filesystem holding `path` (POSIX `df -Pk`); `None` when unknown.
fn free_bytes(path: &Path) -> Option<u64> {
    let out = std::process::Command::new("df").arg("-Pk").arg(path).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().nth(1)?;
    let t: Vec<&str> = line.split_whitespace().collect();
    let pct = t.iter().rposition(|x| x.ends_with('%'))?;
    t.get(pct.checked_sub(1)?)?.parse::<u64>().ok().map(|kb| kb * 1024)
}

/// Link the shared n-gram table next to shard 1 as `<stem>-00002-of-00002.gguf`.
fn link_ngram_shard(dir: &Path, resolved: &Resolved) -> Result<()> {
    let (Some(main), Some(ng)) = (resolved.files.first(), resolved.files.get(1)) else { return Ok(()) };
    if !select::basename(&ng.path).contains("-ngram-") {
        return Ok(());
    }
    let main_base = select::basename(&main.path);
    let Some(stem) = main_base.strip_suffix("-00001-of-00002.gguf") else { return Ok(()) };
    let target = download::safe_join(dir, &ng.path)?;
    let parent = select::parent(&main.path);
    let rel = if parent.is_empty() {
        format!("{stem}-00002-of-00002.gguf")
    } else {
        format!("{parent}/{stem}-00002-of-00002.gguf")
    };
    let link = download::safe_join(dir, &rel)?;
    if link.symlink_metadata().is_ok() {
        std::fs::remove_file(&link)?;
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(&target, &link)?;
    #[cfg(not(unix))]
    if std::os::windows::fs::symlink_file(&target, &link).is_err() {
        std::fs::hard_link(&target, &link)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn link_header() {
        let mut h = reqwest::header::HeaderMap::new();
        h.insert(
            reqwest::header::LINK,
            "<https://huggingface.co/api/models/a/b/tree/main?recursive=true&cursor=xyz>; rel=\"next\""
                .parse()
                .unwrap(),
        );
        assert_eq!(next_link(&h).unwrap(), "https://huggingface.co/api/models/a/b/tree/main?recursive=true&cursor=xyz");
        assert_eq!(next_link(&reqwest::header::HeaderMap::new()), None);
    }

    #[test]
    fn token_not_in_debug() {
        let cfg = HubConfig { token: Some("hf_SECRET".into()), ..HubConfig::default() };
        assert!(!format!("{cfg:?}").contains("hf_SECRET"));
        let hub = Hub::new(cfg).unwrap();
        assert!(!format!("{hub:?}").contains("hf_SECRET"));
    }

    struct TestServer {
        endpoint: String,
        log: Arc<Mutex<Vec<String>>>,
    }

    /// Minimal HTTP/1.1 server: tree API + `/resolve/` with Range support.
    async fn spawn_server(name: &'static str, content: Arc<Vec<u8>>) -> TestServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let log = Arc::new(Mutex::new(Vec::new()));
        let sha = hex::encode(Sha256::digest(&content[..]));
        let tree = format!(
            r#"[{{"type":"directory","path":"sub","size":0}},{{"type":"file","path":"README.md","size":5}},{{"type":"file","path":"{name}","size":{len},"lfs":{{"oid":"{sha}","size":{len}}}}}]"#,
            len = content.len()
        );
        let log2 = log.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { return };
                let (content, tree, log) = (content.clone(), tree.clone(), log2.clone());
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                        match sock.read(&mut tmp).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => buf.extend_from_slice(&tmp[..n]),
                        }
                    }
                    let req = String::from_utf8_lossy(&buf).into_owned();
                    let mut lines = req.lines();
                    let path = lines.next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("/").to_string();
                    let range: Option<u64> = lines.find_map(|l| {
                        let l = l.to_ascii_lowercase();
                        l.strip_prefix("range: bytes=").and_then(|r| r.trim_end_matches('-').parse().ok())
                    });
                    log.lock()
                        .unwrap()
                        .push(format!("{path} range={}", range.map(|r| r.to_string()).unwrap_or_default()));
                    let (head, body): (String, Vec<u8>) = if path.starts_with("/api/models/test/repo/tree/main") {
                        (
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
                                tree.len()
                            ),
                            tree.into_bytes(),
                        )
                    } else if path == format!("/test/repo/resolve/main/{name}") {
                        match range {
                            Some(s) if (s as usize) < content.len() => (
                                format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{}/{}\r\nContent-Length: {}\r\n",
                                    content.len() - 1,
                                    content.len(),
                                    content.len() - s as usize
                                ),
                                content[s as usize..].to_vec(),
                            ),
                            Some(_) => ("HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\n".into(), Vec::new()),
                            None => (
                                format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n", content.len()),
                                content.to_vec(),
                            ),
                        }
                    } else {
                        ("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n".into(), Vec::new())
                    };
                    let _ = sock.write_all(format!("{head}Connection: close\r\n\r\n").as_bytes()).await;
                    let _ = sock.write_all(&body).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        TestServer { endpoint: format!("http://{addr}"), log }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let d = std::env::temp_dir().join(format!("tllm-hub-test-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn content() -> Arc<Vec<u8>> {
        let mut x: u32 = 0x1234_5678;
        Arc::new(
            (0..300_000)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    (x >> 24) as u8
                })
                .collect(),
        )
    }

    fn hub(endpoint: &str, cache: &std::path::Path) -> Hub {
        Hub::new(HubConfig {
            endpoint: endpoint.to_string(),
            token: Some("hf_testtoken".into()),
            cache_dir: cache.to_path_buf(),
            allow_low_bit: false,
            concurrency: 2,
        })
        .unwrap()
    }

    #[tokio::test]
    async fn resume_verify_skip_remove() {
        const NAME: &str = "Model-Q8_0.gguf";
        let data = content();
        let srv = spawn_server(NAME, data.clone()).await;
        let cache = temp_dir("resume");
        let hub = hub(&srv.endpoint, &cache);

        // Pre-seed a correct partial download.
        let dir = hub.model_dir("test/repo", "main");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{NAME}.part")), &data[..123_457]).unwrap();

        let r = ModelRef::parse("test/repo").unwrap();
        let last = Arc::new(Mutex::new(None));
        let last2 = last.clone();
        let local = hub.pull(&r, move |p| *last2.lock().unwrap() = Some(p)).await.unwrap();

        assert!(
            srv.log.lock().unwrap().iter().any(|l| l.contains("/resolve/main/") && l.ends_with("range=123457")),
            "expected a resumed Range request: {:?}",
            srv.log.lock().unwrap()
        );
        assert_eq!(std::fs::read(&local.main).unwrap(), *data);
        assert!(!dir.join(format!("{NAME}.part")).exists());
        let sidecar = std::fs::read_to_string(dir.join(format!("{NAME}.sha256"))).unwrap();
        assert_eq!(sidecar.trim(), hex::encode(Sha256::digest(&data[..])));
        assert_eq!(local.quant, "Q8_0");
        assert_eq!(local.model_ref, "test/repo:Q8_0");
        assert_eq!(local.total_bytes, data.len() as u64);
        let p = last.lock().unwrap().clone().unwrap();
        assert_eq!((p.downloaded, p.total), (data.len() as u64, data.len() as u64));
        assert!(dir.join("tuerillm-manifest-Q8_0.json").exists());

        // Second pull: file skipped (no new resolve request).
        let before = srv.log.lock().unwrap().iter().filter(|l| l.contains("/resolve/")).count();
        hub.pull(&r, |_| {}).await.unwrap();
        let after = srv.log.lock().unwrap().iter().filter(|l| l.contains("/resolve/")).count();
        assert_eq!(before, after);

        assert_eq!(hub.list_local().unwrap(), vec![local.clone()]);
        assert_eq!(hub.find_local(&r), Some(local.clone()));
        assert_eq!(hub.find_local(&ModelRef::parse("test/repo:q8_0").unwrap()), Some(local.clone()));
        assert_eq!(hub.find_local(&ModelRef::parse("test/repo:Q4_K_M").unwrap()), None);

        let freed = hub.remove(&r).unwrap();
        assert!(freed >= data.len() as u64);
        assert!(hub.list_local().unwrap().is_empty());
        assert!(hub.remove(&r).is_err());
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[tokio::test]
    async fn corrupt_part_fails_checksum() {
        const NAME: &str = "Model-Q8_0.gguf";
        let data = content();
        let srv = spawn_server(NAME, data.clone()).await;
        let cache = temp_dir("corrupt");
        let hub = hub(&srv.endpoint, &cache);
        let dir = hub.model_dir("test/repo", "main");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{NAME}.part")), vec![0u8; 50_000]).unwrap();

        let err = hub.pull(&ModelRef::parse("test/repo").unwrap(), |_| {}).await.unwrap_err();
        assert!(matches!(err, HubError::Checksum { .. }), "{err:?}");
        assert!(!dir.join(format!("{NAME}.part")).exists());
        assert!(!dir.join(NAME).exists());

        // A retry now downloads cleanly from scratch.
        let local = hub.pull(&ModelRef::parse("test/repo").unwrap(), |_| {}).await.unwrap();
        assert_eq!(std::fs::read(&local.main).unwrap(), *data);
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[tokio::test]
    async fn missing_repo_is_404() {
        let srv = spawn_server("x.gguf", content()).await;
        let cache = temp_dir("404");
        let hub = hub(&srv.endpoint, &cache);
        let err = hub.resolve(&ModelRef::parse("nobody/nothing").unwrap()).await.unwrap_err();
        assert!(matches!(err, HubError::Status { status: 404, .. }), "{err:?}");
        assert!(!err.to_string().contains("hf_testtoken"));
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[tokio::test]
    #[ignore = "network: resolves a real Hugging Face repo"]
    async fn live_resolve_glimmer() {
        let cache = temp_dir("live");
        let hub = Hub::new(HubConfig { cache_dir: cache.clone(), ..HubConfig::default() }).unwrap();
        let res = hub.resolve(&ModelRef::parse("unsloth/Muse-Glimmer-1.5-30B-GGUF").unwrap()).await.unwrap();
        eprintln!("{res:#?}");
        assert_eq!(res.quant, "Q8_0");
        assert!(!res.files.is_empty());
        assert!(res.files.iter().all(|f| f.sha256.is_some() && f.size > 0));
        let _ = std::fs::remove_dir_all(&cache);
    }
}
