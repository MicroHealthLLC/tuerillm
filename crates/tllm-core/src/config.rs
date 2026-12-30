//! Configuration: defaults < config file < environment (`TLLM_*`) < CLI flags.
//!
//! Every leaf key has a dotted path (`server.port`, `engine.kv_cache_dtype`) that works
//! the same in the TOML file, in `tuerillm config set`, and as an environment variable
//! (`TLLM_SERVER_PORT`, `TLLM_ENGINE_KV_CACHE_DTYPE`). That makes the same binary easy
//! to drive from a Kubernetes ConfigMap, a Docker `-e`, or a VM's systemd unit.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
#[derive(Default)]
pub struct Config {
    pub server: ServerConfig,
    pub security: SecurityConfig,
    pub limits: LimitsConfig,
    pub engine: EngineConfig,
    pub hub: HubSettings,
    pub ptc: PtcSettings,
    pub log: LogConfig,
    #[serde(rename = "models", skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<ModelEntry>,
    #[serde(rename = "mcp", skip_serializing_if = "Vec::is_empty")]
    pub mcp: Vec<McpEntry>,
    #[serde(rename = "key_policies", skip_serializing_if = "Vec::is_empty")]
    pub key_policies: Vec<KeyPolicy>,
}

/// Operating mode of TueriLLM: production multi-tenant `server` (default) or local `desktop`
/// (Strata + LocalMaxxer curated catalog and tiered VRAM/RAM/SSD fit planner).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum RunMode {
    #[default]
    Server,
    Desktop,
}

impl RunMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "server" => Ok(Self::Server),
            "desktop" => Ok(Self::Desktop),
            other => bail!("invalid run mode {other:?}: expected \"server\" or \"desktop\""),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Server => "server",
            Self::Desktop => "desktop",
        }
    }

    pub fn is_desktop(self) -> bool {
        self == Self::Desktop
    }
}

impl std::fmt::Display for RunMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for RunMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    /// Operating mode: `server` (default) or `desktop` (overridable via `TLLM_MODE`).
    #[serde(default)]
    pub mode: RunMode,
    pub host: String,
    pub port: u16,
    /// Optional. Empty = no auth (fine behind a gateway or for a lab box).
    /// Supports `name:sk-...` OR hashed `name:sha256:<hex>`.
    pub api_keys: Vec<String>,
    /// Optional file with one key per line (`key`, `name:key`, or `name:sha256:<hex>`).
    /// Re-read on SIGHUP.
    pub api_keys_file: String,
    /// Optional dedicated API key for `POST /mcp` (plaintext or `sha256:<hex>`).
    /// When set, `/mcp` requires this key (or an `admin` key policy) even if `/v1/*` is open.
    #[serde(default)]
    pub mcp_api_key: String,
    /// Optional HS256 JWT secret (raw or `file:/path/to/0600-keyfile`) for mutually authenticated
    /// TueriDev <-> TueriLLM sessions protecting both `/v1/*` and `/mcp`.
    #[serde(default)]
    pub jwt_secret: String,
    /// Auto-unload and exit after this many seconds with zero active requests (0 = disabled).
    #[serde(default)]
    pub idle_timeout_secs: u64,
    pub cors_origins: Vec<String>,
    pub request_timeout_secs: u64,
    pub max_request_mb: u64,
    /// Seconds to drain in-flight requests on SIGTERM before exit.
    pub shutdown_grace_secs: u64,
    /// Expose Prometheus metrics at /metrics.
    pub metrics: bool,
    /// Optional separate port for /metrics and health checks (0 = same port).
    pub admin_port: u16,
    pub default_model: String,
    /// Optional PEM certificate chain path for native HTTPS/TLS.
    pub tls_cert: String,
    /// Optional PEM private key path for native HTTPS/TLS.
    pub tls_key: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            mode: RunMode::Server,
            host: "0.0.0.0".into(),
            port: 8080,
            api_keys: vec![],
            api_keys_file: String::new(),
            mcp_api_key: String::new(),
            jwt_secret: String::new(),
            idle_timeout_secs: 0,
            cors_origins: vec![],
            request_timeout_secs: 900,
            max_request_mb: 64,
            shutdown_grace_secs: 30,
            metrics: true,
            admin_port: 0,
            default_model: String::new(),
            tls_cert: String::new(),
            tls_key: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default, deny_unknown_fields)]
pub struct SecurityConfig {
    /// Allowed client IPs or IPv4 CIDRs (e.g. `["127.0.0.1", "10.0.0.0/8"]`); empty = allow all.
    pub ip_allowlist: Vec<String>,
    /// Emit structured audit log events for authentication, ACL denials, and quota breaches.
    pub audit_log: bool,
    /// Allow multimodal `image_url` fetches to private/loopback/link-local IPs (default false = SSRF blocked).
    pub allow_private_image_urls: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct KeyPolicy {
    pub name: String,
    /// Plaintext secret OR `sha256:<64-hex>` hash.
    pub key: String,
    /// `inference` (default) or `admin`.
    pub role: String,
    /// Allowed model names (`[]` or `["*"]` = all loaded models).
    pub models: Vec<String>,
    /// Allow server-side MCP and `run_code` sandbox tools for this tenant.
    pub allow_mcp: bool,
    pub requests_per_minute: u32,
    pub tokens_per_minute: u32,
    pub daily_token_budget: u64,
    pub max_concurrent: u32,
}

impl Default for KeyPolicy {
    fn default() -> Self {
        Self {
            name: String::new(),
            key: String::new(),
            role: "inference".into(),
            models: vec![],
            allow_mcp: true,
            requests_per_minute: 0,
            tokens_per_minute: 0,
            daily_token_budget: 0,
            max_concurrent: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedKeyPolicy {
    pub name: String,
    /// Either raw key or `sha256:<lower-hex>`.
    pub secret_or_hash: String,
    pub role: String,
    pub models: Vec<String>,
    pub allow_mcp: bool,
    pub requests_per_minute: u32,
    pub tokens_per_minute: u32,
    pub daily_token_budget: u64,
    pub max_concurrent: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct LimitsConfig {
    /// Per API key; 0 = unlimited.
    pub requests_per_minute: u32,
    /// Per API key token rate limit (prompt + completion tokens/min); 0 = unlimited.
    pub tokens_per_minute: u32,
    /// Per API key rolling 24-hour token budget; 0 = unlimited.
    pub daily_token_budget: u64,
    /// Per API key; 0 = unlimited.
    pub max_concurrent_per_key: u32,
    /// Hard cap on `max_tokens` a client may ask for.
    pub max_tokens_cap: u32,
    /// Max queued (not yet running) requests before 429.
    pub max_queue: u32,
}

impl Default for LimitsConfig {
    fn default() -> Self {
        Self {
            requests_per_minute: 0,
            tokens_per_minute: 0,
            daily_token_budget: 0,
            max_concurrent_per_key: 0,
            max_tokens_cap: 65536,
            max_queue: 1024,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    /// "all", or a comma list of CUDA ordinals ("0,1"). Respects CUDA_VISIBLE_DEVICES.
    pub gpus: String,
    /// Fraction of each GPU's free memory TueriLLM may claim.
    pub gpu_memory_fraction: f64,
    /// auto | f16 | bf16 | fp8. auto = fp8 on Ada+ for models trained with an fp8 KV
    /// cache (NemoChonk), otherwise the model dtype (fp16 on Turing).
    pub kv_cache_dtype: String,
    pub kv_block_size: u32,
    /// Token budget per engine step (chunked prefill).
    pub max_batch_tokens: u32,
    /// Max sequences decoding at once.
    pub max_seqs: u32,
    /// Reuse KV for shared prompt prefixes. Off by default: the model backends keep a
    /// contiguous per-sequence KV cache and do not yet honor the engine's block table,
    /// so a reused prefix would make decode start past the backend's cache ("kv cache
    /// gap"). Turn on only with a backend that implements block-level prefix caching.
    pub prefix_cache: bool,
    /// auto | off | mtp | draft | dflash | ngram. auto uses the model's MTP head or a pulled draft model.
    pub speculative: String,
    pub spec_tokens: u32,
    /// Largest concurrent decode batch size that runs speculative rounds (`0` = single-stream only).
    pub spec_max_batch: u32,
    /// Optional explicit draft / EAGLE / MTP sidecar path or Hugging Face ref.
    pub spec_draft_model: String,
    pub cuda_graphs: bool,
    /// Largest decode batch size captured into CUDA graphs (`vLLM` / `SGLang` `--cuda-graph-max-bs`).
    pub cuda_graph_max_bs: u32,
    /// Tokens per prefill forward slice (`SGLang` `--chunked-prefill-size`, `0` = backend default).
    pub chunked_prefill_size: u32,
    /// Allow chunked prefill alongside active decodes in the same scheduler step (`SGLang` `--enable-mixed-chunk`).
    pub enable_mixed_chunk: bool,
    /// Queue admission policy: `fair` (tenant round-robin), `fcfs` (arrival order), or `lpm` (longest cached prefix).
    pub schedule_policy: String,
    /// Overlap scheduling (`vLLM` `--async-scheduling`, `SGLang` overlap scheduler): schedule and
    /// prepare step N+1 on the CPU while the GPU runs step N. Env `TLLM_ASYNC_SCHED` overrides.
    pub async_scheduling: bool,
    /// Run batched speculative decoding inside the scheduler step (`vLLM` V1) instead of as
    /// extra rounds after a plain decode step. Env `TLLM_SPEC_IN_STEP` overrides.
    pub spec_in_step: bool,
    /// `vLLM` `--long-prefill-token-threshold`: max prefill tokens per prompt per step while others
    /// decode or wait (`0` = auto: `max_batch_tokens / 4`, `512..=2048`).
    pub long_prefill_token_threshold: u32,
    /// Decode batch sizes captured into CUDA graphs, comma list (`vLLM` `--cuda-graph-sizes`,
    /// `SGLang` `--cuda-graph-bs`); empty = backend default buckets up to `cuda_graph_max_bs`.
    pub cuda_graph_batch_sizes: String,
    /// Tensor-parallel collective transport: `auto`, `shm`, `host`, `p2p`, `ring`, or `off`.
    pub allreduce_strategy: String,
    /// auto | tp | dp | ep | pp. auto: data-parallel replicas when a model fits on one
    /// GPU (best multi-user throughput), expert-parallel for MoE that do not, tensor
    /// parallel otherwise.
    pub parallel: String,
    /// auto | off | on. Strata-style tiered experts: hot experts in VRAM, cold ones in
    /// pinned host RAM with predictive prefetch. Used only when weights don't fit VRAM.
    pub expert_offload: String,
    /// Pinned host memory budget for offloaded experts, GiB (0 = auto: half of RAM).
    pub host_memory_gb: u32,
    /// Refuse quantizations under ~4.0 bits/weight when `quant_policy == "strict"` unless true.
    pub allow_low_bit: bool,
    /// Quantization policy: `warn` (serve all GGUF bit sizes, warn on <4-bit), `strict` (refuse <4-bit unless allow_low_bit), or `allow`.
    pub quant_policy: String,
    /// Optional In-Situ Quantization for unquantized F32/BF16/F16 weights at load: `none`, `q8_0`, or `q4_0`.
    pub isq: String,
    /// Tokens of context per sequence when a model doesn't set one.
    pub default_context: u32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            gpus: "all".into(),
            gpu_memory_fraction: 0.92,
            kv_cache_dtype: "auto".into(),
            kv_block_size: 16,
            max_batch_tokens: 8192,
            max_seqs: 256,
            prefix_cache: true,
            speculative: "auto".into(),
            spec_tokens: 3,
            spec_max_batch: 8,
            spec_draft_model: String::new(),
            cuda_graphs: true,
            cuda_graph_max_bs: 64,
            chunked_prefill_size: 4096,
            enable_mixed_chunk: true,
            schedule_policy: "fair".into(),
            async_scheduling: false,
            spec_in_step: false,
            long_prefill_token_threshold: 0,
            cuda_graph_batch_sizes: String::new(),
            allreduce_strategy: "auto".into(),
            parallel: "auto".into(),
            expert_offload: "auto".into(),
            host_memory_gb: 0,
            allow_low_bit: false,
            quant_policy: "warn".into(),
            isq: "none".into(),
            default_context: 32768,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct HubSettings {
    pub endpoint: String,
    /// Optional; HF_TOKEN env is used when empty. Prefer the env var or token_file.
    pub token: String,
    pub token_file: String,
    /// Model cache. Mount a volume / PVC here in containers.
    pub cache_dir: String,
    pub concurrency: u32,
    /// Never touch the network (air-gapped): only serve models already in cache_dir.
    pub offline: bool,
}

impl Default for HubSettings {
    fn default() -> Self {
        Self {
            endpoint: "https://huggingface.co".into(),
            token: String::new(),
            token_file: String::new(),
            cache_dir: String::new(),
            concurrency: 4,
            offline: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct PtcSettings {
    /// Offer the `run_code` tool so models can script tool calls.
    pub enabled: bool,
    pub timeout_ms: u64,
    pub max_tool_calls: u32,
    pub max_output_kb: u32,
}

impl Default for PtcSettings {
    fn default() -> Self {
        Self { enabled: true, timeout_ms: 30_000, max_tool_calls: 50, max_output_kb: 64 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct LogConfig {
    /// error | warn | info | debug | trace, or a tracing filter string.
    pub level: String,
    /// text | json. json is the right choice under Kubernetes.
    pub format: String,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self { level: "info".into(), format: "text".into() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default, deny_unknown_fields)]
pub struct ModelEntry {
    /// Name clients send as `model`.
    pub name: String,
    /// Hugging Face ref (`unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0`) or a local path to a
    /// .gguf / safetensors directory.
    pub source: String,
    /// Optional per-model GPU list, overrides engine.gpus.
    pub gpus: String,
    /// Optional context length (0 = engine default, capped at the model's maximum).
    pub context: u32,
    /// Optional per-model override of engine.parallel.
    pub parallel: String,
    /// Optional draft/MTP override: a ref or path, or "off".
    pub draft: String,
    /// Optional per-model speculative mode override (`auto`, `off`, `mtp`, `dflash`, `draft`, `ngram`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub speculative: String,
    /// Optional per-model speculative draft token count (`0` = engine.spec_tokens).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub spec_tokens: u32,
    /// Optional per-model KV cache dtype override (`auto`, `f16`, `bf16`, `fp8`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub kv_cache_dtype: String,
    /// Optional per-model In-Situ Quantization override (`none`, `q8_0`, `q4_k`, `q4_0`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub isq: String,
    /// Optional per-model max concurrent sequences (`0` = engine.max_seqs).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub max_seqs: u32,
    /// Optional per-model max batched tokens (`0` = engine.max_batch_tokens).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub max_batch_tokens: u32,
    /// Load vision projector if the repo has one.
    pub vision: bool,
    /// Optional explicit task/modality override (`chat`, `omni`, `embed`, `rerank`, `classify`, `stt`, `tts`, `music`, `video`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub task: String,
    pub default: bool,
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// Normalize vLLM / SGLang KV cache dtype aliases (`fp16` -> `f16`, `fp8_e4m3`/`fp8_e5m2` -> `fp8`).
pub fn normalize_kv_cache_dtype(s: &str) -> String {
    match s.trim().to_ascii_lowercase().as_str() {
        "fp16" | "half" | "float16" => "f16".into(),
        "bfloat16" => "bf16".into(),
        "fp8_e4m3" | "fp8_e5m2" | "fp8_inc" => "fp8".into(),
        other => other.into(),
    }
}

/// Normalize vLLM / SGLang speculative algorithm names (`eagle`/`eagle3` -> `dflash`, `lookahead`/`prompt_lookup` -> `ngram`).
pub fn normalize_speculative_mode(s: &str) -> String {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" | "false" | "0" | "disabled" => "off".into(),
        "true" | "1" | "on" => "auto".into(),
        "eagle" | "eagle3" | "dflash2" | "dflash-2" => "dflash".into(),
        "nextn" => "mtp".into(),
        "prompt_lookup" | "lookup" | "lookahead" | "suffix" => "ngram".into(),
        "standalone" | "medusa" => "draft".into(),
        "loop-draft" | "loopdraft" => "loop_draft".into(),
        other => other.into(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default, deny_unknown_fields)]
pub struct McpEntry {
    pub name: String,
    /// stdio | http
    #[serde(rename = "type")]
    pub kind: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub url: String,
    /// Optional API key sent as `Authorization: Bearer <key>` on HTTP MCP requests (supports `env:VAR_NAME`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub api_key: String,
    pub headers: BTreeMap<String, String>,
    #[serde(default = "yes")]
    pub enabled: bool,
    pub timeout_secs: u64,
}

fn yes() -> bool {
    true
}

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/var/lib/tuerillm"))
}

pub fn default_cache_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("TLLM_MODELS") {
        return PathBuf::from(p);
    }
    home_dir().join(".tuerillm").join("models")
}

/// Where we look for a config file, in order.
pub fn search_paths() -> Vec<PathBuf> {
    let mut v = vec![PathBuf::from("tuerillm.toml")];
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME") {
        v.push(PathBuf::from(x).join("tuerillm/config.toml"));
    }
    v.push(home_dir().join(".config/tuerillm/config.toml"));
    v.push(PathBuf::from("/etc/tuerillm/config.toml"));
    v
}

/// The file `config set` writes to when none is given.
pub fn default_write_path() -> PathBuf {
    if let Some(p) = std::env::var_os("TLLM_CONFIG") {
        return PathBuf::from(p);
    }
    search_paths().into_iter().find(|p| p.exists()).unwrap_or_else(|| home_dir().join(".config/tuerillm/config.toml"))
}

/// Result of loading: the config plus where values came from (for `config list`).
pub struct Loaded {
    pub config: Config,
    pub file: Option<PathBuf>,
    pub env_overrides: Vec<(String, String)>,
}

impl Config {
    /// Load: defaults, then the file (explicit path, `TLLM_CONFIG`, or search), then env.
    pub fn load(explicit: Option<&Path>) -> Result<Loaded> {
        let file = match explicit {
            Some(p) => Some(p.to_path_buf()),
            None => std::env::var_os("TLLM_CONFIG")
                .map(PathBuf::from)
                .or_else(|| search_paths().into_iter().find(|p| p.exists())),
        };
        let mut doc = toml::Value::try_from(Config::default())?;
        if let Some(f) = &file {
            if f.exists() {
                let text = std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?;
                let user: toml::Value = toml::from_str(&text).with_context(|| format!("parsing {}", f.display()))?;
                merge(&mut doc, user);
            } else if explicit.is_some() {
                bail!("config file {} does not exist (run `tuerillm setup` to create one)", f.display());
            }
        }
        let env_overrides = apply_env(&mut doc, std::env::vars())?;
        let config: Config = doc.try_into().context("invalid configuration")?;
        Ok(Loaded { config, file, env_overrides })
    }

    pub fn from_toml_str(s: &str) -> Result<Config> {
        let mut doc = toml::Value::try_from(Config::default())?;
        merge(&mut doc, toml::from_str(s)?);
        Ok(doc.try_into()?)
    }

    pub fn to_toml_string(&self) -> Result<String> {
        Ok(toml::to_string_pretty(self)?)
    }

    /// Problems that would stop the server or hurt it, as human sentences.
    pub fn validate(&self) -> Vec<String> {
        let mut p = vec![];
        let e = &self.engine;
        if !(0.1..=0.99).contains(&e.gpu_memory_fraction) {
            p.push(format!("engine.gpu_memory_fraction = {} must be between 0.1 and 0.99", e.gpu_memory_fraction));
        }
        let kvd_norm = normalize_kv_cache_dtype(&e.kv_cache_dtype);
        if !["auto", "f16", "bf16", "fp8"].contains(&kvd_norm.as_str()) {
            p.push(format!("engine.kv_cache_dtype = {:?} must be auto, f16, bf16 or fp8", e.kv_cache_dtype));
        }
        if !e.kv_block_size.is_power_of_two() || e.kv_block_size > 256 {
            p.push("engine.kv_block_size must be a power of two <= 256".into());
        }
        let spec_norm = normalize_speculative_mode(&e.speculative);
        if !["auto", "off", "mtp", "draft", "dflash", "ngram", "loop_draft"].contains(&spec_norm.as_str()) {
            p.push("engine.speculative must be auto, off, mtp, draft, dflash, ngram or loop_draft".into());
        }
        if !["fair", "fcfs", "lpm"].contains(&e.schedule_policy.to_ascii_lowercase().as_str()) {
            p.push("engine.schedule_policy must be fair, fcfs or lpm".into());
        }
        if parse_batch_sizes(&e.cuda_graph_batch_sizes).is_err() {
            p.push(format!(
                "engine.cuda_graph_batch_sizes = {:?} must be a comma list of positive integers",
                e.cuda_graph_batch_sizes
            ));
        }
        if !["auto", "shm", "host", "p2p", "ring", "off"].contains(&e.allreduce_strategy.to_ascii_lowercase().as_str())
        {
            p.push("engine.allreduce_strategy must be auto, shm, host, p2p, ring or off".into());
        }
        if !["warn", "strict", "allow"].contains(&e.quant_policy.as_str()) {
            p.push("engine.quant_policy must be warn, strict or allow".into());
        }
        if !["none", "off", "auto", "q8_0", "q8", "q4_k", "q4k", "q4_k_m", "q4_k_s", "q4_0", "q4"]
            .contains(&e.isq.to_ascii_lowercase().as_str())
        {
            p.push("engine.isq must be none, q8_0, q4_k or q4_0".into());
        }
        if self.server.tls_cert.is_empty() != self.server.tls_key.is_empty() {
            p.push("server.tls_cert and server.tls_key must both be set or both be empty".into());
        }
        for kp in &self.key_policies {
            if kp.name.is_empty() || kp.key.is_empty() {
                p.push("every [[key_policies]] entry must set both name and key".into());
            }
            if !["inference", "admin"].contains(&kp.role.as_str()) {
                p.push(format!("key_policies {:?}: role {:?} must be inference or admin", kp.name, kp.role));
            }
        }
        {
            // Accept an optional explicit degree the planner understands: `tp4` or `tp:4`
            // pins the strategy to that degree (must be a positive power of two). A bare
            // base keeps the auto-chosen degree.
            let pv = e.parallel.as_str();
            let base = pv.trim_end_matches(|c: char| c.is_ascii_digit());
            let base = base.strip_suffix(':').unwrap_or(base);
            let degree_str = pv[base.len()..].strip_prefix(':').unwrap_or(&pv[base.len()..]);
            let degree_ok = degree_str.is_empty()
                || degree_str.parse::<usize>().map(|d| d > 0 && d.is_power_of_two()).unwrap_or(false);
            if !["auto", "tp", "dp", "ep", "pp"].contains(&base) || !degree_ok {
                p.push(
                    "engine.parallel must be auto, tp, dp, ep or pp, optionally with a power-of-two degree (e.g. tp4)"
                        .into(),
                );
            }
        }
        if !["auto", "on", "off"].contains(&e.expert_offload.as_str()) {
            p.push("engine.expert_offload must be auto, on or off".into());
        }
        if e.gpus != "all" && parse_gpu_list(&e.gpus).is_none() {
            p.push(format!("engine.gpus = {:?} must be \"all\" or a list like \"0,1\"", e.gpus));
        }
        if !["text", "json"].contains(&self.log.format.as_str()) {
            p.push("log.format must be text or json".into());
        }
        let mut names = std::collections::HashSet::new();
        for m in &self.models {
            if m.name.is_empty() {
                p.push(format!("a [[models]] entry with source {:?} has no name", m.source));
            }
            if m.source.is_empty() {
                p.push(format!("model {:?} has no source", m.name));
            }
            if !names.insert(&m.name) {
                p.push(format!("model name {:?} is used twice", m.name));
            }
            if !m.gpus.is_empty() && m.gpus != "all" && parse_gpu_list(&m.gpus).is_none() {
                p.push(format!("model {:?}: gpus {:?} is not a list like \"0,1\"", m.name, m.gpus));
            }
        }
        if self.models.iter().filter(|m| m.default).count() > 1 {
            p.push("more than one model has default = true".into());
        }
        for m in &self.mcp {
            match m.kind.as_str() {
                "stdio" if m.command.is_empty() => p.push(format!("mcp {:?}: stdio needs command", m.name)),
                "http" if m.url.is_empty() => p.push(format!("mcp {:?}: http needs url", m.name)),
                "stdio" | "http" => {}
                k => p.push(format!("mcp {:?}: type {k:?} must be stdio or http", m.name)),
            }
        }
        if self.server.api_keys.is_empty()
            && self.server.api_keys_file.is_empty()
            && self.key_policies.is_empty()
            && self.server.host != "127.0.0.1"
        {
            p.push(
                "warning: no API keys set and the server listens beyond localhost; anyone who can reach it can use it"
                    .into(),
            );
        }
        p
    }

    /// Resolve the full set of API keys (inline + file + key_policies). Map: key_or_hash -> tenant name.
    pub fn api_keys(&self) -> Result<BTreeMap<String, String>> {
        let mut out = BTreeMap::new();
        for pol in self.resolved_key_policies()? {
            out.insert(pol.secret_or_hash, pol.name);
        }
        Ok(out)
    }

    /// Resolve all configured keys (`server.api_keys`, `server.api_keys_file`, and `[[key_policies]]`)
    /// into full per-tenant authorization & quota records.
    pub fn resolved_key_policies(&self) -> Result<Vec<ResolvedKeyPolicy>> {
        let mut out: Vec<ResolvedKeyPolicy> = Vec::new();
        let default_pol = |name: String, secret_or_hash: String, lim: &LimitsConfig| ResolvedKeyPolicy {
            name,
            secret_or_hash,
            role: "inference".into(),
            models: vec![],
            allow_mcp: true,
            requests_per_minute: lim.requests_per_minute,
            tokens_per_minute: lim.tokens_per_minute,
            daily_token_budget: lim.daily_token_budget,
            max_concurrent: lim.max_concurrent_per_key,
        };
        for (i, k) in self.server.api_keys.iter().enumerate() {
            let (name, key) = split_key(k).unwrap_or((format!("key{}", i + 1), k.clone()));
            out.push(default_pol(name, key, &self.limits));
        }
        if !self.server.api_keys_file.is_empty() {
            let text = std::fs::read_to_string(&self.server.api_keys_file)
                .with_context(|| format!("reading api_keys_file {}", self.server.api_keys_file))?;
            for (i, line) in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).enumerate() {
                let (name, key) = split_key(line).unwrap_or((format!("file-key{}", i + 1), line.to_string()));
                out.push(default_pol(name, key, &self.limits));
            }
        }
        for kp in &self.key_policies {
            out.push(ResolvedKeyPolicy {
                name: kp.name.clone(),
                secret_or_hash: kp.key.clone(),
                role: if kp.role.is_empty() { "inference".into() } else { kp.role.clone() },
                models: kp.models.clone(),
                allow_mcp: kp.allow_mcp,
                requests_per_minute: if kp.requests_per_minute > 0 {
                    kp.requests_per_minute
                } else {
                    self.limits.requests_per_minute
                },
                tokens_per_minute: if kp.tokens_per_minute > 0 {
                    kp.tokens_per_minute
                } else {
                    self.limits.tokens_per_minute
                },
                daily_token_budget: if kp.daily_token_budget > 0 {
                    kp.daily_token_budget
                } else {
                    self.limits.daily_token_budget
                },
                max_concurrent: if kp.max_concurrent > 0 {
                    kp.max_concurrent
                } else {
                    self.limits.max_concurrent_per_key
                },
            });
        }
        Ok(out)
    }

    /// Model cache directory: `hub.cache_dir`, else `$TLLM_MODELS`, else ~/.tuerillm/models.
    pub fn cache_dir(&self) -> PathBuf {
        if self.hub.cache_dir.is_empty() {
            default_cache_dir()
        } else {
            PathBuf::from(&self.hub.cache_dir)
        }
    }

    pub fn hf_token(&self) -> Option<String> {
        if !self.hub.token.is_empty() {
            return Some(self.hub.token.clone());
        }
        if !self.hub.token_file.is_empty() {
            if let Ok(t) = std::fs::read_to_string(&self.hub.token_file) {
                return Some(t.trim().to_string());
            }
        }
        std::env::var("HF_TOKEN").or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN")).ok()
    }
}

fn split_key(s: &str) -> Option<(String, String)> {
    // Support `tenant:sha256:<hex>` as well as `tenant:sk-...` (while bare `sha256:<hex>` has no tenant prefix).
    if s.starts_with("sha256:") {
        return None;
    }
    let (n, k) = s.split_once(':')?;
    (!n.is_empty() && !k.is_empty() && !n.contains(char::is_whitespace)).then(|| (n.to_string(), k.to_string()))
}

/// Hash a raw API key into `sha256:<64-lower-hex>` so plaintext secrets never need to be stored on disk.
pub fn hash_api_key(raw: &str) -> String {
    use sha2::Digest;
    let digest = sha2::Sha256::digest(raw.as_bytes());
    format!("sha256:{}", hex::encode(digest))
}

/// Constant-time verification of a single stored secret (plaintext or `sha256:<hex>`).
pub fn verify_secret(stored: &str, presented: &str) -> bool {
    use sha2::Digest;
    if stored.is_empty() || presented.is_empty() {
        return false;
    }
    if let Some(stored_hex) = stored.strip_prefix("sha256:") {
        let presented_hash = hex::encode(sha2::Sha256::digest(presented.as_bytes()));
        ct_eq(stored_hex.as_bytes(), presented_hash.as_bytes())
            || ct_eq(stored_hex.to_ascii_lowercase().as_bytes(), presented_hash.as_bytes())
    } else {
        ct_eq(stored.as_bytes(), presented.as_bytes())
    }
}

/// Constant-time API key verification supporting both plaintext keys and `sha256:<hex>` digests.
pub fn verify_api_key(policies: &[ResolvedKeyPolicy], presented: &str) -> Option<ResolvedKeyPolicy> {
    let mut matched: Option<ResolvedKeyPolicy> = None;
    for pol in policies {
        if verify_secret(&pol.secret_or_hash, presented) {
            matched = Some(pol.clone());
        }
    }
    matched
}

pub(crate) fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= (ba ^ bb) as usize;
    }
    diff == 0
}

pub fn parse_gpu_list(s: &str) -> Option<Vec<u32>> {
    s.split(',').map(|x| x.trim().parse().ok()).collect::<Option<Vec<u32>>>().filter(|v| !v.is_empty())
}

/// Deep-merge `src` into `dst` (tables merge, everything else replaces).
pub fn merge(dst: &mut toml::Value, src: toml::Value) {
    match (dst, src) {
        (toml::Value::Table(d), toml::Value::Table(s)) => {
            for (k, v) in s {
                match d.get_mut(&k) {
                    Some(existing) => merge(existing, v),
                    None => {
                        d.insert(k, v);
                    }
                }
            }
        }
        (d, s) => *d = s,
    }
}

/// Every scalar leaf of the default config, as (dotted path, default value).
pub fn leaf_keys() -> Vec<(String, toml::Value)> {
    let doc = toml::Value::try_from(Config::default()).expect("default config serializes");
    let mut out = vec![];
    walk(&doc, String::new(), &mut out);
    out
}

fn walk(v: &toml::Value, prefix: String, out: &mut Vec<(String, toml::Value)>) {
    match v {
        toml::Value::Table(t) => {
            for (k, v) in t {
                let p = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
                walk(v, p, out);
            }
        }
        other => out.push((prefix, other.clone())),
    }
}

pub fn env_name(path: &str) -> String {
    format!("TLLM_{}", path.replace('.', "_").to_uppercase())
}

fn apply_env(doc: &mut toml::Value, vars: impl Iterator<Item = (String, String)>) -> Result<Vec<(String, String)>> {
    let vars: BTreeMap<String, String> = vars.collect();
    let mut applied = vec![];
    for (path, default) in leaf_keys() {
        let name = env_name(&path);
        if let Some(raw) = vars.get(&name) {
            let v = coerce(raw, &default).with_context(|| format!("environment variable {name}"))?;
            set_path(doc, &path, v)?;
            applied.push((name, path));
        }
    }
    // Short aliases commonly used in containers and Desktop Mode.
    if let Some(m) = vars.get("TLLM_SERVER_MODE") {
        let parsed = RunMode::parse(m).with_context(|| "environment variable TLLM_SERVER_MODE")?;
        set_path(doc, "server.mode", toml::Value::String(parsed.as_str().into()))?;
    } else if let Some(m) = vars.get("TLLM_MODE") {
        let parsed = RunMode::parse(m).with_context(|| "environment variable TLLM_MODE")?;
        set_path(doc, "server.mode", toml::Value::String(parsed.as_str().into()))?;
        applied.push(("TLLM_MODE".into(), "server.mode".into()));
    }
    if let Some(k) = vars.get("TLLM_API_KEYS") {
        let v = coerce(k, &toml::Value::Array(vec![]))?;
        set_path(doc, "server.api_keys", v)?;
        applied.push(("TLLM_API_KEYS".into(), "server.api_keys".into()));
    }
    if let Some(mk) = vars.get("TLLM_MCP_API_KEY").filter(|_| !vars.contains_key("TLLM_SERVER_MCP_API_KEY")) {
        set_path(doc, "server.mcp_api_key", toml::Value::String(mk.clone()))?;
        applied.push(("TLLM_MCP_API_KEY".into(), "server.mcp_api_key".into()));
    }
    if let Some(js) = vars.get("TLLM_JWT_SECRET").filter(|_| !vars.contains_key("TLLM_SERVER_JWT_SECRET")) {
        set_path(doc, "server.jwt_secret", toml::Value::String(js.clone()))?;
        applied.push(("TLLM_JWT_SECRET".into(), "server.jwt_secret".into()));
    }
    if let Some(it) = vars.get("TLLM_IDLE_TIMEOUT_SECS").filter(|_| !vars.contains_key("TLLM_SERVER_IDLE_TIMEOUT_SECS"))
    {
        let v = coerce(it, &toml::Value::Integer(0)).with_context(|| "environment variable TLLM_IDLE_TIMEOUT_SECS")?;
        set_path(doc, "server.idle_timeout_secs", v)?;
        applied.push(("TLLM_IDLE_TIMEOUT_SECS".into(), "server.idle_timeout_secs".into()));
    }
    if let Some(p) = vars.get("PORT").filter(|_| !vars.contains_key("TLLM_SERVER_PORT")) {
        set_path(doc, "server.port", coerce(p, &toml::Value::Integer(0))?)?;
        applied.push(("PORT".into(), "server.port".into()));
    }
    Ok(applied)
}

/// Parse a string into the same TOML type as `like`.
pub fn coerce(raw: &str, like: &toml::Value) -> Result<toml::Value> {
    Ok(match like {
        toml::Value::Boolean(_) => toml::Value::Boolean(match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            o => bail!("expected true/false, got {o:?}"),
        }),
        toml::Value::Integer(_) => {
            toml::Value::Integer(raw.trim().parse().with_context(|| format!("expected an integer, got {raw:?}"))?)
        }
        toml::Value::Float(_) => {
            toml::Value::Float(raw.trim().parse().with_context(|| format!("expected a number, got {raw:?}"))?)
        }
        toml::Value::Array(_) => {
            let t = raw.trim();
            if t.starts_with('[') {
                toml::from_str::<toml::Table>(&format!("v = {t}"))?.remove("v").unwrap()
            } else {
                toml::Value::Array(
                    t.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| toml::Value::String(s.into()))
                        .collect(),
                )
            }
        }
        _ => toml::Value::String(raw.to_string()),
    })
}

pub fn get_path<'a>(doc: &'a toml::Value, path: &str) -> Option<&'a toml::Value> {
    path.split('.').try_fold(doc, |v, k| v.get(k))
}

pub fn set_path(doc: &mut toml::Value, path: &str, value: toml::Value) -> Result<()> {
    let mut cur = doc;
    let parts: Vec<&str> = path.split('.').collect();
    for (i, k) in parts.iter().enumerate() {
        let table = cur.as_table_mut().with_context(|| format!("{path}: {} is not a table", parts[..i].join(".")))?;
        if i == parts.len() - 1 {
            table.insert((*k).to_string(), value);
            return Ok(());
        }
        cur = table.entry((*k).to_string()).or_insert_with(|| toml::Value::Table(Default::default()));
    }
    unreachable!()
}

/// Parse a CUDA-graph batch-size list (`"1,2,4,8"`, spaces allowed; empty = none), sorted and
/// deduplicated.
pub fn parse_batch_sizes(s: &str) -> Result<Vec<u32>> {
    let mut v = s
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|x| !x.is_empty())
        .map(|x| match x.parse::<u32>() {
            Ok(n) if n > 0 => Ok(n),
            _ => anyhow::bail!("invalid batch size {x:?}"),
        })
        .collect::<Result<Vec<u32>>>()?;
    v.sort_unstable();
    v.dedup();
    Ok(v)
}

/// Edit a config file in place: set a dotted key, type-checked against the defaults.
/// Comments are not preserved (TOML round-trip); `config edit` is there for hand edits.
pub fn file_set(path: &Path, key: &str, raw: &str) -> Result<()> {
    let default = leaf_keys()
        .into_iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
        .with_context(|| format!("unknown key {key:?} (see `tuerillm config keys`)"))?;
    let mut doc = read_doc(path)?;
    set_path(&mut doc, key, coerce(raw, &default)?)?;
    write_checked(path, &doc)
}

pub fn file_unset(path: &Path, key: &str) -> Result<bool> {
    let mut doc = read_doc(path)?;
    let parts: Vec<&str> = key.split('.').collect();
    let (last, parents) = parts.split_last().context("empty key")?;
    let mut cur = &mut doc;
    for p in parents {
        match cur.get_mut(*p) {
            Some(v) => cur = v,
            None => return Ok(false),
        }
    }
    let removed = cur.as_table_mut().and_then(|t| t.remove(*last)).is_some();
    write_checked(path, &doc)?;
    Ok(removed)
}

pub fn read_doc(path: &Path) -> Result<toml::Value> {
    if !path.exists() {
        return Ok(toml::Value::Table(Default::default()));
    }
    toml::from_str(&std::fs::read_to_string(path)?).with_context(|| format!("parsing {}", path.display()))
}

/// Validate that the merged result still deserializes, then write atomically.
pub fn write_checked(path: &Path, doc: &toml::Value) -> Result<()> {
    let mut full = toml::Value::try_from(Config::default())?;
    merge(&mut full, doc.clone());
    let _: Config = full.try_into().context("the change would make the config invalid")?;
    write_atomic(path, &toml::to_string_pretty(doc)?)
}

pub fn write_atomic(path: &Path, text: &str) -> Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("toml.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// One-line help for each key, used by `config keys`, `config get` and the wizard.
pub fn key_help(path: &str) -> &'static str {
    match path {
        "server.mode" => {
            "Operating mode: server (production multi-tenant) or desktop (curated Strata/LocalMaxxer local workstation)"
        }
        "server.host" => "Address to listen on (0.0.0.0 in containers, 127.0.0.1 for local only)",
        "server.port" => "HTTP port for the OpenAI-compatible API",
        "server.api_keys" => "Optional API keys clients must send as Bearer tokens (\"name:key\" or \"key\")",
        "server.api_keys_file" => "Optional file of keys, one per line (mount a Kubernetes Secret here)",
        "server.mcp_api_key" => "Optional dedicated API key (raw or sha256:<hex>) for POST /mcp administration",
        "server.jwt_secret" => "Optional HS256 JWT secret (raw or file:/path) protecting /v1/* and /mcp",
        "server.idle_timeout_secs" => {
            "Auto-unload and shut down after N idle seconds with no active requests (0 = off)"
        }
        "server.cors_origins" => "Browser origins allowed to call the API (empty = none)",
        "server.request_timeout_secs" => "Max seconds for one request",
        "server.max_request_mb" => "Max request body size in MiB (images make bodies large)",
        "server.shutdown_grace_secs" => "Seconds to finish in-flight requests after SIGTERM",
        "server.metrics" => "Serve Prometheus metrics at /metrics",
        "server.admin_port" => "Separate port for /metrics, /healthz, /readyz (0 = API port)",
        "server.default_model" => "Model used when a request names none",
        "server.tls_cert" => "PEM certificate chain file for native HTTPS/TLS (empty = plain HTTP)",
        "server.tls_key" => "PEM private key file for native HTTPS/TLS (empty = plain HTTP)",
        "security.ip_allowlist" => "Client IPs or IPv4 CIDRs allowed to connect (empty = allow all)",
        "security.audit_log" => "Emit structured security audit logs for auth, ACLs, and quotas",
        "security.allow_private_image_urls" => "Allow multimodal image_url fetches to private/loopback IPs",
        "limits.requests_per_minute" => "Per-key request rate limit (0 = unlimited)",
        "limits.tokens_per_minute" => "Per-key prompt + completion token rate limit per minute (0 = unlimited)",
        "limits.daily_token_budget" => "Per-key rolling 24-hour token budget (0 = unlimited)",
        "limits.max_concurrent_per_key" => "Per-key concurrent request limit (0 = unlimited)",
        "limits.max_tokens_cap" => "Largest max_tokens a client may request",
        "limits.max_queue" => "Requests allowed to wait before the server answers 429",
        "engine.gpus" => "GPUs to use: \"all\" or a list like \"0,1\"",
        "engine.gpu_memory_fraction" => "Share of each GPU's free memory to claim (0.1-0.99)",
        "engine.kv_cache_dtype" => "KV cache precision: auto, f16, bf16, fp8",
        "engine.kv_block_size" => "Tokens per KV cache page",
        "engine.max_batch_tokens" => "Tokens processed per engine step (bigger = more throughput, more latency)",
        "engine.max_seqs" => "Max sequences generating at the same time",
        "engine.prefix_cache" => "Reuse KV cache for shared prompt prefixes (system prompts, tools)",
        "engine.speculative" => "Speculative decoding: auto, off, mtp, draft, dflash, ngram",
        "engine.spec_tokens" => "Tokens drafted per speculative step",
        "engine.spec_max_batch" => "Largest concurrent decode batch size that runs speculative rounds (0 = B=1 only)",
        "engine.spec_draft_model" => "Optional explicit speculative draft / EAGLE / MTP sidecar path or HF ref",
        "engine.cuda_graphs" => "Capture decode steps as CUDA graphs (lower CPU overhead)",
        "engine.cuda_graph_max_bs" => "Largest decode batch size captured into CUDA graphs",
        "engine.chunked_prefill_size" => "Tokens per prefill forward slice (0 = backend default)",
        "engine.enable_mixed_chunk" => "Allow chunked prefill slices in the same step as active decodes",
        "engine.schedule_policy" => "Queue admission policy: fair (tenant round-robin), fcfs, or lpm (longest prefix)",
        "engine.async_scheduling" => "Overlap scheduling: prepare step N+1 on the CPU while the GPU runs step N",
        "engine.spec_in_step" => "Run batched speculative decoding inside the scheduler step (vLLM V1 style)",
        "engine.long_prefill_token_threshold" => {
            "Max prefill tokens per prompt per step while others decode (0 = auto)"
        }
        "engine.cuda_graph_batch_sizes" => {
            "Decode batch sizes captured into CUDA graphs, e.g. \"1,2,4,8,16,32\" (empty = auto)"
        }
        "engine.allreduce_strategy" => "Tensor-parallel collective transport: auto, shm, host, p2p, ring, or off",
        "engine.parallel" => "Multi-GPU layout: auto, tp, dp, ep, pp",
        "engine.expert_offload" => "Keep cold MoE experts in host RAM when VRAM is short: auto, on, off",
        "engine.host_memory_gb" => "Pinned host RAM for offloaded experts in GiB (0 = auto)",
        "engine.allow_low_bit" => "Allow quantizations under ~4.0 bits/weight even when quant_policy is strict",
        "engine.quant_policy" => "Quantization policy: warn (serve all, warn on <4-bit), strict, or allow",
        "engine.isq" => "In-Situ Quantization for F32/BF16/F16 weights at load: none, q8_0, q4_0",
        "engine.default_context" => "Context length when a model entry sets none",
        "hub.endpoint" => "Hugging Face endpoint (change for a mirror)",
        "hub.token" => "Hugging Face token (prefer HF_TOKEN or hub.token_file)",
        "hub.token_file" => "File holding the Hugging Face token",
        "hub.cache_dir" => {
            "Where models are stored; empty = $TLLM_MODELS or ~/.tuerillm/models (mount a volume here in containers)"
        }
        "hub.concurrency" => "Parallel downloads",
        "hub.offline" => "Air-gapped: never contact the hub, only use cached models",
        "ptc.enabled" => "Offer the run_code tool for programmatic tool calls",
        "ptc.timeout_ms" => "Max run time of one run_code script",
        "ptc.max_tool_calls" => "Max tool calls one script may make",
        "ptc.max_output_kb" => "Max console/result size a script may return",
        "log.level" => "Log level: error, warn, info, debug, trace",
        "log.format" => "Log format: text or json (json for Kubernetes)",
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid_and_roundtrip() {
        let c = Config::default();
        let s = c.to_toml_string().unwrap();
        assert_eq!(Config::from_toml_str(&s).unwrap(), c);
        assert!(c.validate().iter().all(|p| p.starts_with("warning")));
    }

    #[test]
    fn file_and_env_layering() {
        let mut doc = toml::Value::try_from(Config::default()).unwrap();
        merge(&mut doc, toml::from_str("[server]\nport = 9000\n[[models]]\nname='g'\nsource='x/y:Q8_0'").unwrap());
        let env = vec![
            ("TLLM_SERVER_PORT".to_string(), "9100".to_string()),
            ("TLLM_ENGINE_PREFIX_CACHE".to_string(), "off".to_string()),
            ("TLLM_API_KEYS".to_string(), "alice:sk-1,sk-2".to_string()),
            ("TLLM_ENGINE_GPU_MEMORY_FRACTION".to_string(), "0.8".to_string()),
        ];
        apply_env(&mut doc, env.into_iter()).unwrap();
        let c: Config = doc.try_into().unwrap();
        assert_eq!(c.server.port, 9100);
        assert!(!c.engine.prefix_cache);
        assert_eq!(c.engine.gpu_memory_fraction, 0.8);
        assert_eq!(c.models[0].source, "x/y:Q8_0");
        let keys = c.api_keys().unwrap();
        assert_eq!(keys.get("sk-1").map(String::as_str), Some("alice"));
        assert_eq!(keys.get("sk-2").map(String::as_str), Some("key2"));
    }

    #[test]
    fn bad_env_value_is_an_error() {
        let mut doc = toml::Value::try_from(Config::default()).unwrap();
        let env = vec![("TLLM_SERVER_PORT".to_string(), "lots".to_string())];
        assert!(apply_env(&mut doc, env.into_iter()).is_err());
    }

    #[test]
    fn file_set_and_unset() {
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-cfg-{}", std::process::id()));
        let p = dir.join("c.toml");
        file_set(&p, "engine.max_seqs", "64").unwrap();
        file_set(&p, "server.api_keys", "a:k1, k2").unwrap();
        assert!(file_set(&p, "engine.nope", "1").is_err());
        assert!(file_set(&p, "engine.max_seqs", "many").is_err());
        let c = Config::load(Some(&p)).unwrap().config;
        assert_eq!(c.engine.max_seqs, 64);
        assert_eq!(c.server.api_keys, vec!["a:k1", "k2"]);
        assert!(file_unset(&p, "engine.max_seqs").unwrap());
        assert_eq!(Config::load(Some(&p)).unwrap().config.engine.max_seqs, 256);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn every_key_has_help() {
        for (k, _) in leaf_keys() {
            assert!(!key_help(&k).is_empty(), "missing help for {k}");
        }
    }

    #[test]
    fn validation_catches_mistakes() {
        let mut c = Config::default();
        c.engine.kv_cache_dtype = "int3".into();
        c.models.push(ModelEntry { name: "a".into(), source: "x".into(), ..Default::default() });
        c.models.push(ModelEntry { name: "a".into(), source: "y".into(), ..Default::default() });
        let p = c.validate();
        assert!(p.iter().any(|m| m.contains("kv_cache_dtype")));
        assert!(p.iter().any(|m| m.contains("used twice")));
    }

    #[test]
    fn run_mode_parsing_and_env_override() {
        assert_eq!(RunMode::default(), RunMode::Server);
        assert_eq!(RunMode::parse("desktop").unwrap(), RunMode::Desktop);
        assert_eq!(RunMode::parse("  SERVER ").unwrap(), RunMode::Server);
        assert!(RunMode::parse("cluster").is_err());
        assert_eq!(RunMode::Desktop.to_string(), "desktop");
        assert_eq!(RunMode::Server.to_string(), "server");

        // Backwards compatibility: existing TOML without mode parses cleanly.
        let legacy = Config::from_toml_str("[server]\nport = 8081\n").unwrap();
        assert_eq!(legacy.server.mode, RunMode::Server);

        // Desktop TOML parses cleanly.
        let desk = Config::from_toml_str("[server]\nmode = \"desktop\"\n").unwrap();
        assert_eq!(desk.server.mode, RunMode::Desktop);

        // TLLM_MODE env override works (case-insensitive) and rejects invalid values.
        let mut doc = toml::Value::try_from(Config::default()).unwrap();
        apply_env(&mut doc, vec![("TLLM_MODE".to_string(), "Desktop".to_string())].into_iter()).unwrap();
        let c: Config = doc.try_into().unwrap();
        assert_eq!(c.server.mode, RunMode::Desktop);

        let mut bad_doc = toml::Value::try_from(Config::default()).unwrap();
        assert!(apply_env(&mut bad_doc, vec![("TLLM_MODE".to_string(), "laptop".to_string())].into_iter()).is_err());

        // Dedicated MCP API key: env override + constant-time raw & sha256 verification + outbound McpEntry.api_key.
        let hashed = hash_api_key("sk-mcp-secret");
        let mut mcp_doc = toml::Value::try_from(Config::default()).unwrap();
        apply_env(&mut mcp_doc, vec![("TLLM_MCP_API_KEY".to_string(), hashed.clone())].into_iter()).unwrap();
        let mc: Config = mcp_doc.try_into().unwrap();
        assert_eq!(mc.server.mcp_api_key, hashed);
        assert!(verify_secret(&mc.server.mcp_api_key, "sk-mcp-secret"));
        assert!(!verify_secret(&mc.server.mcp_api_key, "wrong-secret"));
        assert!(verify_secret("raw-mcp-token", "raw-mcp-token"));
        assert!(!verify_secret("", "raw-mcp-token"));

        let with_mcp = Config::from_toml_str(
            "[[mcp]]\nname = \"ext\"\ntype = \"http\"\nurl = \"https://mcp.example/rpc\"\napi_key = \"sk-ext\"\n",
        )
        .unwrap();
        assert_eq!(with_mcp.mcp[0].api_key, "sk-ext");
    }
}
