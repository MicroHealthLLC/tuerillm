//! `tuerillm` — the TueriLLM command line.
//!
//! Every setting can come from the config file, a `TLLM_*` environment variable, or a
//! flag. `tuerillm setup` walks through everything with menus; `tuerillm config …`
//! does the same non-interactively for scripts, Dockerfiles and Helm hooks.

mod cfgcmd;
mod commands;
mod install;
mod ops_cli;
mod screen;
mod tls;
mod tui;
mod uninstall;
mod update;

#[cfg(all(feature = "cuda", not(target_os = "macos")))]
mod wizard;
#[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
mod wizard {
    use std::path::Path;

    use anyhow::Result;
    use dialoguer::theme::ColorfulTheme;
    use dialoguer::{Confirm, Input, Select};
    use tllm_core::config::{self, Config, ModelEntry, RunMode};
    use tllm_core::desktop::recommend_models;

    use crate::cfgcmd::{generate_key, write_path};
    use crate::commands::{detect_desktop_hardware, fit_tier_badge};

    /// Lightweight cross-platform setup wizard for non-CUDA / macOS Apple Silicon builds.
    pub async fn run(explicit: Option<&Path>) -> Result<()> {
        let path = write_path(explicit);
        let mut c = if path.exists() { Config::load(Some(&path))?.config } else { Config::default() };
        let theme = ColorfulTheme::default();
        println!("TueriLLM Setup (Desktop / Cross-Platform) — config: {}", path.display());

        let modes = [
            "Desktop Mode (recommended: Strata/LocalMaxxer/Colibri curated models for TueriDev)",
            "Server Mode (multi-user OpenAI/vLLM API, unrestricted Hugging Face repos)",
        ];
        let def_mode = usize::from(c.server.mode == RunMode::Server);
        let Some(mi) =
            Select::with_theme(&theme).with_prompt("Operating mode").items(modes).default(def_mode).interact_opt()?
        else {
            return Ok(());
        };
        c.server.mode = if mi == 0 { RunMode::Desktop } else { RunMode::Server };
        if c.server.mode == RunMode::Desktop && c.server.host == "0.0.0.0" {
            c.server.host = "127.0.0.1".into();
        }

        let hw = detect_desktop_hardware(&c.cache_dir());
        let recs = recommend_models(&hw);
        let mut model_labels: Vec<String> = recs
            .iter()
            .map(|r| {
                let pack = r.best_pack.map(|p| p.name).unwrap_or("-");
                format!(
                    "{}  {}  ({} · {:.2} GB download)",
                    fit_tier_badge(r.tier, false),
                    r.model_label,
                    pack,
                    r.download_gb as f64 * 1.073_741_824
                )
            })
            .collect();
        model_labels.push("Skip model selection for now".into());
        if let Some(pick) = Select::with_theme(&theme)
            .with_prompt("Select a default model for your hardware")
            .items(&model_labels)
            .default(0)
            .interact_opt()?
        {
            if let Some(rec) = recs.get(pick) {
                if let Some(pack) = rec.best_pack {
                    for m in &mut c.models {
                        m.default = false;
                    }
                    c.models.retain(|m| m.name != rec.model_id);
                    c.models.push(ModelEntry {
                        name: rec.model_id.into(),
                        source: pack.source_ref(),
                        default: true,
                        ..Default::default()
                    });
                }
            }
        }

        c.server.host = Input::with_theme(&theme).with_prompt("Listen host").default(c.server.host).interact_text()?;
        c.server.port = Input::with_theme(&theme).with_prompt("Listen port").default(c.server.port).interact_text()?;

        if c.server.api_keys.is_empty()
            && Confirm::with_theme(&theme)
                .with_prompt("Generate a SHA-256 hashed API key? (No = open local mode)")
                .default(false)
                .interact()?
        {
            let k = generate_key();
            let digest = config::hash_api_key(&k);
            c.server.api_keys.push(format!("default:{digest}"));
            println!("\n  Your API key: {k}\n  (Save it now — only its SHA-256 digest is stored on disk)\n");
        }

        if Confirm::with_theme(&theme)
            .with_prompt(format!("Save configuration to {}?", path.display()))
            .default(true)
            .interact()?
        {
            config::write_atomic(&path, &c.to_toml_string()?)?;
            println!("✓ Saved {}", path.display());
            println!("  Next: run `tuerillm desktop` for the interactive TUI or `tuerillm desktop serve`.");
        }
        Ok(())
    }
}

use std::io::IsTerminal;
use std::path::PathBuf;

use anyhow::Result;
use clap::{Args, CommandFactory, Parser, Subcommand};
use tllm_core::arch::Arch;
use tllm_core::config::RunMode;
use tllm_core::gpu::GpuInfo;

/// Whether the NVIDIA CUDA driver (`libcuda.so` / `nvcuda.dll`) is available in this build and host.
pub(crate) fn cuda_driver_present() -> bool {
    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    {
        tllm_cuda::driver_present()
    }
    #[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
    {
        false
    }
}

/// Enumerate visible NVIDIA CUDA GPUs (empty on macOS, non-CUDA builds, or machines without an NVIDIA driver).
pub(crate) fn cuda_discover() -> Result<Vec<GpuInfo>> {
    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    {
        tllm_cuda::discover()
    }
    #[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
    {
        Ok(vec![])
    }
}

/// Verify embedded PTX JIT compilation on CUDA GPU `ordinal`.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub(crate) fn cuda_verify_ptx_jit(ordinal: usize) -> Result<()> {
    tllm_cuda::verify_ptx_jit(ordinal)
}

#[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
#[allow(dead_code)]
pub(crate) fn cuda_verify_ptx_jit(_ordinal: usize) -> Result<()> {
    anyhow::bail!("CUDA support is disabled in this build")
}

/// Whether the CUDA kernel backend supports `arch` in this build.
pub(crate) fn cuda_kernels_ready(arch: &Arch) -> bool {
    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    {
        tllm_cuda::backend::kernels_ready(arch)
    }
    #[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
    {
        let _ = arch;
        false
    }
}

fn parse_run_mode(s: &str) -> std::result::Result<RunMode, String> {
    RunMode::parse(s).map_err(|e| e.to_string())
}

const ABOUT: &str = "TueriLLM: pure-Rust multimodal LLM, Omni, STT, TTS, Music, Video & BERT server (NVIDIA CUDA, Apple Metal, AMD/Intel Vulkan/DX12 & CPU).";
const AFTER: &str = "\
Getting started:
  tuerillm                            Launch the full-screen TUI: menus, chat & command output
  tuerillm classic                    The classic step-by-step menu Control Center
  tuerillm desktop                    Launch Desktop Mode TUI (Strata/LocalMaxxer/Colibri for TueriDev)
  tuerillm desktop status             Detect GPUs/iGPUs, RAM & disk storage + ranked model fit table
  tuerillm desktop models             List all curated Strata, LocalMaxxer & Colibri models with est. tok/s
  tuerillm desktop serve qwen4-35b-a3b  Start local Desktop server on 127.0.0.1:8080 (native /v1/* API)
  tuerillm tune Qwen/Qwen3-8B-GGUF    1-step GPU + model AutoTune (max context & max users)
  tuerillm serve Qwen/Qwen3-8B-GGUF --autotune
  tuerillm catalog                    Browse popular Chat, Omni, STT, TTS, Music, Video & BERT models
  tuerillm mcp-serve                  MCP server so AI agents can configure & manage TueriLLM
  tuerillm bench --concurrency 1,4,16 Measure TTFT, ITL, and multi-user tok/s
  tuerillm doctor                     Verify driver, GPUs/iGPUs, PTX JIT, RAM, storage & security
  tuerillm stop                       Stop the local server (unloads the model; `--port N`, `--all`)
  tuerillm update                     Update to the latest GitHub release (`--check` to only check)
  tuerillm install                    Add `tuerillm` and its short name `tllm` to your PATH
  tuerillm uninstall                  Remove TueriLLM completely (`--yes`, `--keep-models`, `--dry-run`)

Every config key is also an environment variable: server.port -> TLLM_SERVER_PORT.
Run `tuerillm config keys` to list them all, `tuerillm <command> --help` for details.";

#[derive(Parser)]
#[command(name = "tuerillm", version, about = ABOUT, after_help = AFTER, propagate_version = true)]
struct Cli {
    /// Config file (default: $TLLM_CONFIG, ./tuerillm.toml, ~/.config/tuerillm/config.toml, /etc/tuerillm/config.toml)
    #[arg(long, short = 'c', global = true, env = "TLLM_CONFIG")]
    config: Option<PathBuf>,
    /// Operating mode: `server` (multi-user datacenter) or `desktop` (Strata/LocalMaxxer/Colibri workstation)
    #[arg(long, global = true, env = "TLLM_MODE", value_parser = parse_run_mode)]
    mode: Option<RunMode>,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Launch the full-screen TUI: menus, chat and command output (default when run with no args)
    #[command(visible_aliases = ["tui", "dashboard"])]
    Ui,
    /// The classic menu-driven Control Center (step-by-step prompts)
    #[command(visible_alias = "menu")]
    Classic,
    /// Local Desktop Mode (Strata/LocalMaxxer/Colibri curated catalog, hardware fit & local TueriDev serving)
    Desktop {
        #[command(subcommand)]
        action: Option<DesktopAction>,
    },
    /// Start the OpenAI/vLLM-compatible multimodal & MCP server
    Serve(Box<ServeArgs>),
    /// 1-step GPU + model Detect & AutoTune for best speed, max context window, and max simultaneous users
    #[command(visible_alias = "autotune")]
    Tune(TuneArgs),
    /// Browse popular curated models across Chat, Omni, STT, TTS, Music, Video, and BERT
    Catalog(CatalogArgs),
    /// Run the Model Context Protocol (MCP) administration server over stdio for AI configuration
    #[command(name = "mcp-serve", visible_alias = "mcp")]
    McpServe,
    /// Interactive setup wizard with menus (quick start or full)
    #[command(visible_alias = "wizard")]
    Setup,
    /// View and change configuration without menus
    #[command(subcommand)]
    Config(cfgcmd::ConfigCmd),
    /// Search Hugging Face for GGUF models (then pull one)
    #[command(visible_alias = "find")]
    Search(SearchArgs),
    /// Download a GGUF model from Hugging Face (owner/repo[:QUANT])
    Pull(PullArgs),
    /// List downloaded models
    #[command(visible_alias = "ls")]
    List {
        /// Emit machine-readable JSON (used by TueriDev's model manager)
        #[arg(long)]
        json: bool,
    },
    /// Delete a downloaded model
    #[command(visible_alias = "remove")]
    Rm {
        /// Model reference, e.g. unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0
        model: String,
    },
    /// Show a model's architecture, size and memory needs (local file, cached or remote)
    Show {
        /// Path to a .gguf, or a Hugging Face reference
        model: String,
    },
    /// Deep GGUF tensor, mixed-quantization (UD-*), and KV-cache inspector
    Inspect {
        /// Path to a .gguf, or a Hugging Face reference
        model: String,
    },
    /// Plan GPU placement and estimate speed and user capacity
    Plan(PlanArgs),
    /// List NVIDIA CUDA & wgpu (Apple Metal / AMD / Intel) GPUs and what each supports
    Gpus,
    /// Diagnose driver, GPUs, PTX JIT, host limits, cache, and security configuration
    Doctor,
    /// Show loaded models, replicas, KV usage, and throughput on a running server
    Ps(ops_cli::TopArgs),
    /// Live terminal monitor for a running TueriLLM server
    Top(ops_cli::TopArgs),
    /// Benchmark TTFT, ITL, and multi-user tokens/sec across concurrency levels
    Bench(ops_cli::BenchArgs),
    /// Chat interactively with a model on a running server (`tuerillm run` / `tuerillm chat`)
    #[command(visible_alias = "chat")]
    Run(RunArgs),
    /// Stop a local TueriLLM server (unloads the model and exits; default port from the config)
    Stop(ops_cli::StopArgs),
    /// Check GitHub for a newer TueriLLM release and update this installation in place
    #[command(visible_alias = "upgrade")]
    Update(update::UpdateArgs),
    /// Register this copy as the `tuerillm` and `tllm` commands (user bin folder + PATH)
    Install(install::InstallArgs),
    /// Remove TueriLLM completely: programs, PATH entries, settings, logs and models (asks first; `--yes`, `--keep-models`, `--dry-run`)
    Uninstall(uninstall::UninstallArgs),
    /// Print shell completions (bash, zsh, fish, powershell, elvish)
    Completions { shell: clap_complete::Shell },
}

#[derive(Subcommand)]
pub enum DesktopAction {
    /// Detect OS, CPU, RAM, free disk storage, GPUs/iGPUs, and ranked Strata/LocalMaxxer/Colibri model fit table
    #[command(visible_aliases = ["hardware", "hw"])]
    Status {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// List all curated Strata, LocalMaxxer & Colibri models with fit tier, best pack, size, and est. tok/s
    #[command(visible_aliases = ["ls", "list"])]
    Models {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Pull an allowlisted Strata/LocalMaxxer/Colibri model (checks allowlist and free disk storage first)
    Pull(DesktopPullArgs),
    /// Start TueriLLM in Desktop Mode serving native OpenAI `/v1/*` API (default 127.0.0.1:8080)
    Serve(Box<DesktopServeArgs>),
}

#[derive(Args)]
pub struct DesktopPullArgs {
    /// Curated desktop model ID (e.g. `qwen4-35b-a3b`, `lfm2.5-8b-a1b:Q4_K_M`) or allowlisted HF repo
    pub model: String,
    /// Only show what would be downloaded without writing weights
    #[arg(long)]
    pub dry_run: bool,
}

#[derive(Args, Default)]
pub struct DesktopServeArgs {
    /// Optional curated desktop model ID, allowlisted HF repo, or local `.gguf` file path
    #[arg(value_name = "MODEL")]
    pub model: Option<String>,
    /// Listen address (default: 127.0.0.1 for local Desktop/TueriDev use)
    #[arg(long)]
    pub host: Option<String>,
    /// Listen port (default: 8080; pass 0 for an ephemeral loopback port)
    #[arg(long, short = 'p')]
    pub port: Option<u16>,
    /// Dedicated API key for `POST /mcp` (plaintext or `sha256:<hex>`)
    #[arg(long = "mcp-api-key", env = "TLLM_MCP_API_KEY")]
    pub mcp_api_key: Option<String>,
    /// Owner-only 0600 file containing an HS256 JWT secret protecting both `/v1/*` and `/mcp`
    #[arg(long = "jwt-secret-file")]
    pub jwt_secret_file: Option<String>,
    /// Path to write the owner-only 0600 DesktopSession JSON once bound (removed on exit)
    #[arg(long = "session-file")]
    pub session_file: Option<String>,
    /// Parent process ID to watch; cleanly unload & exit if parent terminates
    #[arg(long = "parent-pid", env = "TLLM_PARENT_PID")]
    pub parent_pid: Option<u32>,
    /// Auto-unload and shut down after N idle seconds with no active requests (0 = disabled)
    #[arg(long = "idle-timeout-secs", env = "TLLM_IDLE_TIMEOUT_SECS")]
    pub idle_timeout_secs: Option<u64>,
    /// Default recurrent loop count for looped models such as Dory2 (1-4); requests may override with `loops`
    #[arg(long = "loops", env = "TLLM_LOOPS", value_parser = clap::value_parser!(u32).range(1..=4))]
    pub loops: Option<u32>,
    /// Native HTTPS/TLS PEM certificate chain file
    #[arg(long = "tls-cert")]
    pub tls_cert: Option<String>,
    /// Native HTTPS/TLS PEM private key file
    #[arg(long = "tls-key")]
    pub tls_key: Option<String>,
    /// Serve HTTPS with a self-signed certificate (generated if missing)
    #[arg(long = "tls-self-signed")]
    pub tls_self_signed: bool,
    /// Compute backend (`auto`, `cuda`, `wgpu`, `cpu`, `mock`)
    #[arg(long, env = "TLLM_BACKEND", default_value = "auto", value_parser = ["auto", "cuda", "wgpu", "cpu", "mock"])]
    pub backend: String,
    /// Maximize context window to the model's full native context length
    #[arg(long = "max-context")]
    pub max_context: bool,
    /// Never contact Hugging Face; serve only cached models
    #[arg(long)]
    pub offline: bool,
    /// Download configured models that are missing, then exit
    #[arg(long)]
    pub pull_only: bool,
    /// Log format
    #[arg(long, value_parser = ["text", "json"])]
    pub log_format: Option<String>,
    /// Log level (error, warn, info, debug, trace)
    #[arg(long)]
    pub log_level: Option<String>,
}

#[derive(Args, Default)]
pub struct ServeArgs {
    /// Optional positional model (path or `owner/repo[:QUANT]`, vLLM `serve <model>` style)
    #[arg(value_name = "MODEL")]
    pub model_pos: Option<String>,
    /// Public model name exposed on `/v1/models` when serving a positional `MODEL` (vLLM alias)
    #[arg(long = "served-model-name")]
    pub served_model_name: Option<String>,
    /// Listen address
    #[arg(long)]
    pub host: Option<String>,
    /// Listen port
    #[arg(long, short = 'p')]
    pub port: Option<u16>,
    /// API key clients must send (repeatable; `name:key`, `key`, or `name:sha256:<hex>`)
    #[arg(long = "api-key")]
    pub api_keys: Vec<String>,
    /// Serve a model: NAME=SOURCE (repeatable; replaces [[models]] from the config)
    #[arg(long = "model", short = 'm')]
    pub models: Vec<String>,
    /// GPUs to use: "all" or "0,1"
    #[arg(long)]
    pub gpus: Option<String>,
    /// Parallel placement strategy: auto | dp | tp | pp | ep (or e.g. `tp4`, `dp2`)
    #[arg(long)]
    pub parallel: Option<String>,
    /// vLLM / SGLang alias: pin tensor-parallel degree (`--tensor-parallel-size` / `--tp` / `--tp-size`)
    #[arg(long = "tensor-parallel-size", visible_aliases = ["tp", "tp-size"])]
    pub tensor_parallel_size: Option<usize>,
    /// vLLM / SGLang alias: pin data-parallel replica count (`--data-parallel-size` / `--dp` / `--dp-size`)
    #[arg(long = "data-parallel-size", visible_aliases = ["dp", "dp-size"])]
    pub data_parallel_size: Option<usize>,
    /// vLLM / SGLang alias: pin expert-parallel degree (`--expert-parallel-size` / `--ep` / `--ep-size`)
    #[arg(long = "expert-parallel-size", visible_aliases = ["ep", "ep-size"])]
    pub expert_parallel_size: Option<usize>,
    /// vLLM / SGLang alias: pin pipeline-parallel stages (`--pipeline-parallel-size` / `--pp` / `--pp-size`)
    #[arg(long = "pipeline-parallel-size", visible_aliases = ["pp", "pp-size"])]
    pub pipeline_parallel_size: Option<usize>,
    /// vLLM / SGLang alias: GPU free-memory fraction (`0.1..=0.99`; `--gpu-memory-utilization` / `--mem-fraction-static` / `--gpu-memory-fraction`)
    #[arg(long = "gpu-memory-utilization", visible_aliases = ["mem-fraction-static", "gpu-memory-fraction"])]
    pub gpu_memory_utilization: Option<f64>,
    /// vLLM / SGLang alias: default/max context length per sequence (`--max-model-len` / `--context-length` / `--context`; `0` = model max)
    #[arg(long = "max-model-len", visible_aliases = ["context", "context-length"])]
    pub max_model_len: Option<u32>,
    /// Maximize context window to the model's full native `context_length` (e.g. 1M / 128K)
    #[arg(long = "max-context")]
    pub max_context: bool,
    /// vLLM / SGLang alias: max concurrent sequences per replica (`--max-num-seqs` / `--max-running-requests`)
    #[arg(long = "max-num-seqs", visible_alias = "max-running-requests")]
    pub max_num_seqs: Option<u32>,
    /// vLLM / SGLang alias: max batched tokens per scheduler step (`--max-num-batched-tokens` / `--max-prefill-tokens`)
    #[arg(long = "max-num-batched-tokens", visible_alias = "max-prefill-tokens")]
    pub max_num_batched_tokens: Option<u32>,
    /// SGLang / vLLM alias: tokens per prefill forward slice (`--chunked-prefill-size`)
    #[arg(long = "chunked-prefill-size")]
    pub chunked_prefill_size: Option<u32>,
    /// vLLM compatibility flag: enable chunked prefill (enabled by default)
    #[arg(long = "enable-chunked-prefill")]
    pub enable_chunked_prefill: bool,
    /// vLLM compatibility flag: disable chunked prefill alongside active decodes
    #[arg(long = "no-enable-chunked-prefill", visible_alias = "disable-mixed-chunk")]
    pub no_enable_chunked_prefill: bool,
    /// SGLang alias: allow prefill chunks in the same step as active decodes
    #[arg(long = "enable-mixed-chunk")]
    pub enable_mixed_chunk: bool,
    /// SGLang / vLLM queue scheduling policy (`fair`, `fcfs`, `lpm`; `--schedule-policy` / `--scheduling-policy`)
    #[arg(long = "schedule-policy", visible_alias = "scheduling-policy")]
    pub schedule_policy: Option<String>,
    /// vLLM `--async-scheduling` / SGLang overlap scheduler: prepare step N+1 on the CPU while the GPU runs step N
    #[arg(long = "async-scheduling", visible_alias = "enable-overlap-schedule")]
    pub async_scheduling: bool,
    /// Disable overlap scheduling (`--no-async-scheduling` / SGLang `--disable-overlap-schedule`)
    #[arg(long = "no-async-scheduling", visible_alias = "disable-overlap-schedule")]
    pub no_async_scheduling: bool,
    /// vLLM `--long-prefill-token-threshold`: max prefill tokens per prompt per step while others decode (`0` = auto)
    #[arg(long = "long-prefill-token-threshold")]
    pub long_prefill_token_threshold: Option<u32>,
    /// KV cache dtype (`auto`, `f16`/`fp16`, `bf16`, `fp8`/`fp8_e4m3`)
    #[arg(long = "kv-cache-dtype")]
    pub kv_cache_dtype: Option<String>,
    /// vLLM alias: tokens per physical KV cache page (`--block-size`)
    #[arg(long = "block-size")]
    pub block_size: Option<u32>,
    /// In-Situ Quantization for F32/BF16/F16 weights at load (`none`, `q8_0`, `q4_k`, `q4_0`; vLLM `--quantization` alias)
    #[arg(long = "isq", visible_alias = "quantization")]
    pub isq: Option<String>,
    /// Quantization floor policy (`warn`, `strict`, `allow`)
    #[arg(long = "quant-policy", value_parser = ["warn", "strict", "allow"])]
    pub quant_policy: Option<String>,
    /// Allow 1–3-bit quantizations even under `--quant-policy strict`
    #[arg(long = "allow-low-bit")]
    pub allow_low_bit: bool,
    /// Enable automatic prefix caching (`--enable-prefix-caching`)
    #[arg(long = "enable-prefix-caching")]
    pub enable_prefix_caching: bool,
    /// Disable automatic prefix caching (`--no-enable-prefix-caching` / `--disable-radix-cache`)
    #[arg(long = "no-enable-prefix-caching", visible_alias = "disable-radix-cache")]
    pub no_enable_prefix_caching: bool,
    /// vLLM / SGLang alias: disable CUDA graphs and run eager kernel launches (`--enforce-eager` / `--disable-cuda-graph`)
    #[arg(long = "enforce-eager", visible_alias = "disable-cuda-graph")]
    pub enforce_eager: bool,
    /// SGLang / vLLM alias: largest decode batch size captured into CUDA graphs (`--cuda-graph-max-bs`)
    #[arg(long = "cuda-graph-max-bs", visible_alias = "max-seq-len-to-capture")]
    pub cuda_graph_max_bs: Option<u32>,
    /// vLLM `--cuda-graph-sizes` / SGLang `--cuda-graph-bs`: decode batch sizes to capture (`1 2 4 8` or `1,2,4,8`)
    #[arg(long = "cuda-graph-sizes", visible_aliases = ["cuda-graph-bs", "cuda-graph-batch-sizes"], num_args = 1.., value_delimiter = ',')]
    pub cuda_graph_sizes: Vec<u32>,
    /// Tensor-parallel collective strategy (`auto`, `shm`, `host`, `p2p`, `ring`, `off`)
    #[arg(long = "allreduce-strategy")]
    pub allreduce_strategy: Option<String>,
    /// vLLM alias: disable custom shared-memory spin all-reduce (`--disable-custom-all-reduce`)
    #[arg(long = "disable-custom-all-reduce")]
    pub disable_custom_all_reduce: bool,
    /// Speculative decoding mode (`auto`, `off`, `mtp`, `draft`, `dflash`/`eagle3`, `ngram`; SGLang `--speculative-algorithm`)
    #[arg(long = "speculative", visible_alias = "speculative-algorithm")]
    pub speculative: Option<String>,
    /// vLLM JSON speculative config (`--speculative-config '{"method":"dflash","num_speculative_tokens":15}'`)
    #[arg(long = "speculative-config")]
    pub speculative_config: Option<String>,
    /// Explicit speculative draft / EAGLE / MTP model path or HF ref (`--speculative-model` / `--speculative-draft-model-path`)
    #[arg(long = "speculative-model", visible_alias = "speculative-draft-model-path")]
    pub speculative_model: Option<String>,
    /// Number of speculative draft tokens (`--num-speculative-tokens` / `--spec-tokens` / `--speculative-num-steps`)
    #[arg(long = "num-speculative-tokens", visible_aliases = ["spec-tokens", "speculative-num-steps"])]
    pub spec_tokens: Option<u32>,
    /// Largest concurrent decode batch size that runs speculative rounds (`--spec-max-batch`)
    #[arg(long = "spec-max-batch")]
    pub spec_max_batch: Option<u32>,
    /// Run batched speculative decoding inside the scheduler step (vLLM V1 style; `--spec-in-step`)
    #[arg(long = "spec-in-step")]
    pub spec_in_step: bool,
    /// Run batched speculative decoding as extra rounds after a plain decode step (legacy)
    #[arg(long = "no-spec-in-step")]
    pub no_spec_in_step: bool,
    /// Optional Jinja chat template file override (`--chat-template`)
    #[arg(long = "chat-template")]
    pub chat_template: Option<PathBuf>,
    /// vLLM compatibility flag: weight/compute dtype hint (`auto`, `bfloat16`, `float16`, `float32`)
    #[arg(long = "dtype")]
    pub dtype: Option<String>,
    /// vLLM compatibility flags (native tool/reasoning parsers are automatic in TueriLLM)
    #[arg(long = "enable-auto-tool-choice")]
    pub enable_auto_tool_choice: bool,
    #[arg(long = "tool-call-parser")]
    pub tool_call_parser: Option<String>,
    #[arg(long = "reasoning-parser")]
    pub reasoning_parser: Option<String>,
    #[arg(long = "no-enable-log-requests", visible_alias = "disable-log-requests")]
    pub no_enable_log_requests: bool,
    /// Native HTTPS/TLS PEM certificate chain file
    #[arg(long = "tls-cert")]
    pub tls_cert: Option<String>,
    /// Native HTTPS/TLS PEM private key file
    #[arg(long = "tls-key")]
    pub tls_key: Option<String>,
    /// Serve HTTPS with a self-signed certificate (generated once into <config dir>/tls/ when
    /// --tls-cert/--tls-key are not set). Clients: `--cacert <config dir>/tls/cert.pem`
    #[arg(long = "tls-self-signed")]
    pub tls_self_signed: bool,
    /// vLLM compatibility flag (accepted as a safe no-op; TueriLLM never executes Python)
    #[arg(long = "trust-remote-code")]
    pub trust_remote_code: bool,
    /// Dedicated API key for `POST /mcp` administration (plaintext or `sha256:<hex>`)
    #[arg(long = "mcp-api-key", env = "TLLM_MCP_API_KEY")]
    pub mcp_api_key: Option<String>,
    /// Owner-only 0600 file containing an HS256 JWT secret protecting both `/v1/*` and `/mcp`
    #[arg(long = "jwt-secret-file")]
    pub jwt_secret_file: Option<String>,
    /// Path to write the owner-only 0600 DesktopSession JSON once bound (removed on exit)
    #[arg(long = "session-file")]
    pub session_file: Option<String>,
    /// Parent process ID to watch; cleanly unload & exit if parent terminates
    #[arg(long = "parent-pid", env = "TLLM_PARENT_PID")]
    pub parent_pid: Option<u32>,
    /// Auto-unload and shut down after N idle seconds with no active requests (0 = disabled)
    #[arg(long = "idle-timeout-secs", env = "TLLM_IDLE_TIMEOUT_SECS")]
    pub idle_timeout_secs: Option<u64>,
    /// Default recurrent loop count for looped models such as Dory2 (1-4); requests may override with `loops`
    #[arg(long = "loops", env = "TLLM_LOOPS", value_parser = clap::value_parser!(u32).range(1..=4))]
    pub loops: Option<u32>,
    /// Compute backend (`auto` picks CUDA on NVIDIA or `wgpu`/tiered CPU on Apple/AMD/Intel; `mock` for tests).
    #[arg(long, env = "TLLM_BACKEND", default_value = "auto", value_parser = ["auto", "cuda", "wgpu", "cpu", "mock"])]
    pub backend: String,
    /// Effective run-mode override injected from global `--mode` or `tuerillm desktop serve`
    #[arg(skip)]
    pub mode_override: Option<RunMode>,
    /// Log format
    #[arg(long, value_parser = ["text", "json"])]
    pub log_format: Option<String>,
    /// Log level (error, warn, info, debug, trace)
    #[arg(long)]
    pub log_level: Option<String>,
    /// Never contact Hugging Face; serve only cached models
    #[arg(long)]
    pub offline: bool,
    /// Download configured models that are missing, then exit (Kubernetes init container)
    #[arg(long)]
    pub pull_only: bool,
    /// Detect GPU(s) + model and auto-tune for best speed, max context window, and max simultaneous users
    #[arg(long)]
    pub autotune: bool,
    /// AutoTune optimization profile (`balanced`, `max_users`, `max_context`, `latency`)
    #[arg(long = "tune-profile", default_value = "balanced")]
    pub tune_profile: String,
    /// Explicit model modality/task override (`chat`, `omni`, `embed`, `rerank`, `classify`, `stt`, `tts`, `music`, `video`)
    #[arg(long)]
    pub task: Option<String>,
}

#[derive(Args)]
pub struct TuneArgs {
    /// Local path, cached ref, or Hugging Face repo (optional: uses default configured model if omitted)
    pub model: Option<String>,
    /// Optimization goal: `balanced`, `max_users`, `max_context`, `latency`
    #[arg(long, short = 'p', default_value = "balanced")]
    pub profile: String,
    /// Simulate GPUs instead of host hardware (e.g. `1xRTX4090`, `2xL40S`, `4xH100`)
    #[arg(long)]
    pub simulate: Option<String>,
    /// Save the tuned settings directly into `config.toml`
    #[arg(long, short = 'a')]
    pub apply: bool,
    /// Optional explicit task hint (`chat`, `omni`, `stt`, `tts`, `music`, `video`, `bert`)
    #[arg(long)]
    pub task: Option<String>,
    /// Emit machine-readable JSON
    #[arg(long)]
    pub json: bool,
}

#[derive(Args)]
pub struct CatalogArgs {
    /// Filter by modality: `all`, `chat`, `omni`, `stt`, `tts`, `music`, `video`, `bert`
    #[arg(long, short = 'm', default_value = "all")]
    pub modality: String,
    /// Pull entry #N from the displayed list and register it
    #[arg(long)]
    pub pull: Option<usize>,
    /// Emit machine-readable JSON
    #[arg(long)]
    pub json: bool,
    /// Effective run-mode override injected from global `--mode`
    #[arg(skip)]
    pub mode_override: Option<RunMode>,
}

#[derive(Args)]
pub struct PullArgs {
    /// owner/repo[@revision][:QUANT] or owner/repo/path/file.gguf
    pub model: String,
    /// Allow 1–3-bit quantizations (lower quality)
    #[arg(long)]
    pub allow_low_bit: bool,
    /// Only show what would be downloaded
    #[arg(long)]
    pub dry_run: bool,
    /// Effective run-mode override injected from global `--mode` or `tuerillm desktop pull`
    #[arg(skip)]
    pub mode_override: Option<RunMode>,
}

#[derive(Args)]
pub struct SearchArgs {
    /// Words to search for, e.g. `glimmer`, `whisper`, `kokoro`, `wan2.1`, `bge`
    #[arg(required = true, num_args = 1..)]
    pub query: Vec<String>,
    /// Maximum results to show
    #[arg(long, short = 'n', default_value_t = 20)]
    pub limit: usize,
    /// Search all Hugging Face formats (GGUF + Safetensors + ONNX) instead of GGUF only
    #[arg(long)]
    pub all: bool,
    /// Filter by modality (`gguf`, `stt`, `tts`, `music`, `video`, `bert`, `omni`)
    #[arg(long)]
    pub modality: Option<String>,
    /// Pull a result by its number without prompting (e.g. --pull 1)
    #[arg(long)]
    pub pull: Option<usize>,
    /// Effective run-mode override injected from global `--mode`
    #[arg(skip)]
    pub mode_override: Option<RunMode>,
}

#[derive(Args)]
pub struct PlanArgs {
    /// Path to a .gguf, or a Hugging Face reference (only headers are fetched)
    pub model: String,
    /// Plan for hypothetical GPUs instead of the ones in this machine, e.g. "4xL4", "2xL40S", "8xT4", "1xRTX5090"
    #[arg(long)]
    pub simulate: Option<String>,
    /// GPUs to use from this machine ("all" or "0,1")
    #[arg(long)]
    pub gpus: Option<String>,
    /// Context length per sequence
    #[arg(long)]
    pub context: Option<u64>,
    /// Force a layout: auto, tp, dp, ep, pp
    #[arg(long)]
    pub parallel: Option<String>,
    /// Pinned host RAM for expert offload, GiB
    #[arg(long)]
    pub host_memory_gb: Option<u64>,
    /// Print JSON
    #[arg(long)]
    pub json: bool,
}

#[derive(Args)]
pub struct RunArgs {
    /// Model name as served (see GET /v1/models)
    pub model: Option<String>,
    /// One-shot prompt; omit for an interactive chat
    pub prompt: Option<String>,
    /// Server URL (default: http://127.0.0.1:<server.port>)
    #[arg(long, env = "TLLM_URL")]
    pub url: Option<String>,
    /// API key (default: TLLM_API_KEY or the first key in the config)
    #[arg(long, env = "TLLM_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    #[command(flatten)]
    pub tls: tls::ClientTls,
    /// System prompt
    #[arg(long)]
    pub system: Option<String>,
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Use the server's MCP tools (server-side execution)
    #[arg(long)]
    pub mcp: bool,
    /// Show the model's reasoning
    #[arg(long)]
    pub show_reasoning: bool,
    /// Effective run-mode override injected from global `--mode`
    #[arg(skip)]
    pub mode_override: Option<RunMode>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let cfg_path = cli.config.clone();
    let mode_override = cli.mode;
    rt.block_on(async move {
        // Post-command "update available" notice for interactive one-shot commands. The TUI
        // shows its own; long-running servers, MCP stdio, completions and `update` skip it.
        let notice = match &cli.cmd {
            None
            | Some(Cmd::Ui)
            | Some(Cmd::Classic)
            | Some(Cmd::Desktop { action: None | Some(DesktopAction::Serve(_)) })
            | Some(Cmd::Serve(_))
            | Some(Cmd::McpServe)
            | Some(Cmd::Top(_))
            | Some(Cmd::Update(_))
            | Some(Cmd::Install(_))
            | Some(Cmd::Uninstall(_))
            | Some(Cmd::Completions { .. }) => None,
            _ => update::spawn_background_check(),
        };
        let result = match cli.cmd {
            None => {
                if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
                    screen::run(cfg_path.as_deref(), mode_override).await
                } else {
                    Cli::command().print_help()?;
                    println!();
                    Ok(())
                }
            }
            Some(Cmd::Ui) => screen::run(cfg_path.as_deref(), mode_override).await,
            Some(Cmd::Classic) => tui::run(cfg_path.as_deref(), mode_override).await,
            Some(Cmd::Desktop { action }) => match action {
                None => screen::run(cfg_path.as_deref(), Some(RunMode::Desktop)).await,
                Some(DesktopAction::Status { json }) => commands::desktop_status(cfg_path.as_deref(), json),
                Some(DesktopAction::Models { json }) => commands::desktop_models_cmd(cfg_path.as_deref(), json),
                Some(DesktopAction::Pull(a)) => {
                    commands::pull(
                        cfg_path.as_deref(),
                        PullArgs {
                            model: a.model,
                            allow_low_bit: true,
                            dry_run: a.dry_run,
                            mode_override: Some(RunMode::Desktop),
                        },
                    )
                    .await
                }
                Some(DesktopAction::Serve(a)) => commands::desktop_serve(cfg_path.as_deref(), *a).await,
            },
            Some(Cmd::Serve(mut a)) => {
                a.mode_override = mode_override;
                commands::serve(cfg_path.as_deref(), *a).await
            }
            Some(Cmd::Tune(a)) => commands::tune(cfg_path.as_deref(), a).await,
            Some(Cmd::Catalog(mut a)) => {
                a.mode_override = mode_override;
                commands::catalog_cmd(cfg_path.as_deref(), a).await
            }
            Some(Cmd::McpServe) => {
                let gpus = cuda_discover().unwrap_or_default();
                tllm_server::mcp_admin::run_stdio(cfg_path.as_deref(), gpus).await
            }
            Some(Cmd::Setup) => wizard::run(cfg_path.as_deref()).await,
            Some(Cmd::Config(c)) => cfgcmd::run(cfg_path.as_deref(), c),
            Some(Cmd::Search(mut a)) => {
                a.mode_override = mode_override;
                commands::search(cfg_path.as_deref(), a).await
            }
            Some(Cmd::Pull(mut a)) => {
                a.mode_override = mode_override;
                commands::pull(cfg_path.as_deref(), a).await
            }
            Some(Cmd::List { json }) => commands::list(cfg_path.as_deref(), json),
            Some(Cmd::Rm { model }) => commands::rm(cfg_path.as_deref(), &model),
            Some(Cmd::Show { model }) => commands::show(cfg_path.as_deref(), &model).await,
            Some(Cmd::Inspect { model }) => ops_cli::inspect(cfg_path.as_deref(), &model).await,
            Some(Cmd::Plan(a)) => commands::plan(cfg_path.as_deref(), a).await,
            Some(Cmd::Gpus) => commands::gpus(),
            Some(Cmd::Doctor) => ops_cli::doctor(cfg_path.as_deref(), mode_override),
            Some(Cmd::Ps(mut a)) => {
                a.once = true;
                ops_cli::top(cfg_path.as_deref(), a).await
            }
            Some(Cmd::Top(a)) => ops_cli::top(cfg_path.as_deref(), a).await,
            Some(Cmd::Bench(a)) => ops_cli::bench(cfg_path.as_deref(), a).await,
            Some(Cmd::Run(mut a)) => {
                a.mode_override = mode_override;
                commands::run_chat(cfg_path.as_deref(), a).await
            }
            Some(Cmd::Stop(a)) => ops_cli::stop(cfg_path.as_deref(), a).await,
            Some(Cmd::Update(a)) => update::run(a).await,
            Some(Cmd::Install(a)) => install::run_install(a),
            Some(Cmd::Uninstall(a)) => uninstall::run(a),
            Some(Cmd::Completions { shell }) => {
                clap_complete::generate(shell, &mut Cli::command(), "tuerillm", &mut std::io::stdout());
                Ok(())
            }
        };
        if result.is_ok() {
            update::print_background_notice(notice).await;
        }
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_is_consistent_and_parses_vllm_sglang_engine_flags() {
        // Every subcommand: short/long flags unique against the global `--config -c` / `--mode`.
        Cli::command().debug_assert();
        let cli = Cli::try_parse_from([
            "tuerillm",
            "serve",
            "--async-scheduling",
            "--cuda-graph-sizes",
            "1",
            "8",
            "2",
            "--long-prefill-token-threshold",
            "256",
            "--spec-in-step",
            "--scheduling-policy",
            "fcfs",
            "--max-num-seqs",
            "64",
            "--max-num-batched-tokens",
            "4096",
            "--num-speculative-tokens",
            "4",
            "--gpu-memory-utilization",
            "0.9",
        ])
        .unwrap();
        let Some(Cmd::Serve(a)) = cli.cmd else { panic!("expected serve") };
        assert!(a.async_scheduling && a.spec_in_step && !a.no_async_scheduling);
        assert_eq!(a.cuda_graph_sizes, vec![1, 8, 2]);
        assert_eq!(a.long_prefill_token_threshold, Some(256));
        assert_eq!(a.schedule_policy.as_deref(), Some("fcfs"));
        assert_eq!((a.max_num_seqs, a.max_num_batched_tokens, a.spec_tokens), (Some(64), Some(4096), Some(4)));
        let cli = Cli::try_parse_from(["tuerillm", "serve", "--disable-overlap-schedule", "--cuda-graph-bs", "1,4,16"])
            .unwrap();
        let Some(Cmd::Serve(a)) = cli.cmd else { panic!("expected serve") };
        assert!(a.no_async_scheduling);
        assert_eq!(a.cuda_graph_sizes, vec![1, 4, 16]);
    }

    #[test]
    fn cli_parses_desktop_mode_flags_and_subcommands() {
        let cli = Cli::try_parse_from(["tuerillm", "--mode", "desktop"]).unwrap();
        assert_eq!(cli.mode, Some(RunMode::Desktop));
        assert!(cli.cmd.is_none());

        let cli = Cli::try_parse_from([
            "tuerillm",
            "serve",
            "--mode",
            "desktop",
            "--mcp-api-key",
            "sk-mcp-1",
            "qwen4-35b-a3b",
        ])
        .unwrap();
        assert_eq!(cli.mode, Some(RunMode::Desktop));
        let Some(Cmd::Serve(a)) = cli.cmd else { panic!("expected serve") };
        assert_eq!(a.mcp_api_key.as_deref(), Some("sk-mcp-1"));
        assert_eq!(a.model_pos.as_deref(), Some("qwen4-35b-a3b"));
        assert_eq!(a.backend, "auto");

        let cli = Cli::try_parse_from(["tuerillm", "upgrade", "--check"]).unwrap();
        assert!(matches!(cli.cmd, Some(Cmd::Update(update::UpdateArgs { check: true, yes: false, .. }))));
        let cli = Cli::try_parse_from(["tuerillm", "update", "-y"]).unwrap();
        assert!(matches!(cli.cmd, Some(Cmd::Update(update::UpdateArgs { yes: true, .. }))));

        let cli = Cli::try_parse_from(["tuerillm", "desktop"]).unwrap();
        assert!(matches!(cli.cmd, Some(Cmd::Desktop { action: None })));

        let cli = Cli::try_parse_from(["tuerillm", "desktop", "hardware", "--json"]).unwrap();
        assert!(matches!(cli.cmd, Some(Cmd::Desktop { action: Some(DesktopAction::Status { json: true }) })));

        let cli = Cli::try_parse_from(["tuerillm", "desktop", "models"]).unwrap();
        assert!(matches!(cli.cmd, Some(Cmd::Desktop { action: Some(DesktopAction::Models { json: false }) })));

        let cli = Cli::try_parse_from(["tuerillm", "list", "--json"]).unwrap();
        assert!(matches!(cli.cmd, Some(Cmd::List { json: true })));
        let cli = Cli::try_parse_from(["tuerillm", "ls"]).unwrap();
        assert!(matches!(cli.cmd, Some(Cmd::List { json: false })));

        let cli = Cli::try_parse_from(["tuerillm", "desktop", "pull", "qwen4-35b-a3b", "--dry-run"]).unwrap();
        let Some(Cmd::Desktop { action: Some(DesktopAction::Pull(p)) }) = cli.cmd else {
            panic!("expected desktop pull");
        };
        assert_eq!(p.model, "qwen4-35b-a3b");
        assert!(p.dry_run);

        let cli = Cli::try_parse_from([
            "tuerillm",
            "desktop",
            "serve",
            "lfm2.5-8b-a1b",
            "--port",
            "0",
            "--tls-self-signed",
            "--jwt-secret-file",
            "/tmp/session.key",
            "--session-file",
            "/tmp/session.json",
            "--parent-pid",
            "4242",
            "--idle-timeout-secs",
            "600",
            "--backend",
            "wgpu",
        ])
        .unwrap();
        let Some(Cmd::Desktop { action: Some(DesktopAction::Serve(s)) }) = cli.cmd else {
            panic!("expected desktop serve");
        };
        assert_eq!(s.model.as_deref(), Some("lfm2.5-8b-a1b"));
        assert_eq!(s.port, Some(0));
        assert!(s.tls_self_signed);
        assert_eq!(s.jwt_secret_file.as_deref(), Some("/tmp/session.key"));
        assert_eq!(s.session_file.as_deref(), Some("/tmp/session.json"));
        assert_eq!(s.parent_pid, Some(4242));
        assert_eq!(s.idle_timeout_secs, Some(600));
        assert_eq!(s.backend, "wgpu");
    }
}
