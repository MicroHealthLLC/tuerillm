//! `tuerillm` — the TueriLLM command line.
//!
//! Every setting can come from the config file, a `TLLM_*` environment variable, or a
//! flag. `tuerillm setup` walks through everything with menus; `tuerillm config …`
//! does the same non-interactively for scripts, Dockerfiles and Helm hooks.

mod cfgcmd;
mod commands;
mod wizard;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Args, CommandFactory, Parser, Subcommand};

const ABOUT: &str = "TueriLLM: fast, lean, multi-user LLM server for NVIDIA GPUs (Turing → Blackwell). Pure Rust.";
const AFTER: &str = "\
Getting started:
  tuerillm setup                      Guided setup with menus (creates the config file)
  tuerillm pull unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0
  tuerillm plan unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --simulate 2xL40S
  tuerillm serve                      Start the OpenAI-compatible API
  tuerillm run glimmer                Chat with a running server

Every config key is also an environment variable: server.port -> TLLM_SERVER_PORT.
Run `tuerillm config keys` to list them all, `tuerillm <command> --help` for details.";

#[derive(Parser)]
#[command(name = "tuerillm", version, about = ABOUT, after_help = AFTER, propagate_version = true)]
struct Cli {
    /// Config file (default: $TLLM_CONFIG, ./tuerillm.toml, ~/.config/tuerillm/config.toml, /etc/tuerillm/config.toml)
    #[arg(long, short = 'c', global = true, env = "TLLM_CONFIG")]
    config: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the OpenAI-compatible server
    Serve(ServeArgs),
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
    List,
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
    /// Plan GPU placement and estimate speed and user capacity
    Plan(PlanArgs),
    /// List NVIDIA GPUs and what each supports
    Gpus,
    /// Chat with a model on a running server
    Run(RunArgs),
    /// Print shell completions (bash, zsh, fish, powershell, elvish)
    Completions { shell: clap_complete::Shell },
}

#[derive(Args, Default)]
pub struct ServeArgs {
    /// Listen address
    #[arg(long)]
    pub host: Option<String>,
    /// Listen port
    #[arg(long, short = 'p')]
    pub port: Option<u16>,
    /// API key clients must send (repeatable; "name:key" or "key")
    #[arg(long = "api-key")]
    pub api_keys: Vec<String>,
    /// Serve a model: NAME=SOURCE (repeatable; replaces [[models]] from the config)
    #[arg(long = "model", short = 'm')]
    pub models: Vec<String>,
    /// GPUs to use: "all" or "0,1"
    #[arg(long)]
    pub gpus: Option<String>,
    /// Parallel placement strategy: auto | dp | tp | pp | ep, optionally with an explicit
    /// degree (e.g. "tp4" pins tensor-parallel to 4 GPUs even when fewer would fit).
    #[arg(long)]
    pub parallel: Option<String>,
    /// Compute backend. `mock` serves the API with a fake model for integration tests.
    #[arg(long, default_value = "cuda", value_parser = ["cuda", "mock"])]
    pub backend: String,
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
}

#[derive(Args)]
pub struct SearchArgs {
    /// Words to search for, e.g. `glimmer` or `qwen 30b`
    #[arg(required = true, num_args = 1..)]
    pub query: Vec<String>,
    /// Maximum results to show
    #[arg(long, short = 'n', default_value_t = 20)]
    pub limit: usize,
    /// Pull a result by its number without prompting (e.g. --pull 1)
    #[arg(long)]
    pub pull: Option<usize>,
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
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let cfg_path = cli.config.clone();
    rt.block_on(async move {
        match cli.cmd {
            Cmd::Serve(a) => commands::serve(cfg_path.as_deref(), a).await,
            Cmd::Setup => wizard::run(cfg_path.as_deref()).await,
            Cmd::Config(c) => cfgcmd::run(cfg_path.as_deref(), c),
            Cmd::Search(a) => commands::search(cfg_path.as_deref(), a).await,
            Cmd::Pull(a) => commands::pull(cfg_path.as_deref(), a).await,
            Cmd::List => commands::list(cfg_path.as_deref()),
            Cmd::Rm { model } => commands::rm(cfg_path.as_deref(), &model),
            Cmd::Show { model } => commands::show(cfg_path.as_deref(), &model).await,
            Cmd::Plan(a) => commands::plan(cfg_path.as_deref(), a).await,
            Cmd::Gpus => commands::gpus(),
            Cmd::Run(a) => commands::run_chat(cfg_path.as_deref(), a).await,
            Cmd::Completions { shell } => {
                clap_complete::generate(shell, &mut Cli::command(), "tuerillm", &mut std::io::stdout());
                Ok(())
            }
        }
    })
}
