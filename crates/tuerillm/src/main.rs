//! `tuerillm` — the TueriLLM command line.
//!
//! Every setting can come from the config file, a `TLLM_*` environment variable, or a
//! flag. `tuerillm setup` walks through everything with menus; `tuerillm config …`
//! does the same non-interactively for scripts, Dockerfiles and Helm hooks.

mod cfgcmd;
mod commands;
mod ops_cli;
mod tls;
mod tui;
mod wizard;

use std::io::IsTerminal;
use std::path::PathBuf;

use anyhow::Result;
use clap::{Args, CommandFactory, Parser, Subcommand};

const ABOUT: &str = "TueriLLM: pure-Rust multimodal LLM, Omni, STT, TTS, Music, Video & BERT server for NVIDIA GPUs.";
const AFTER: &str = "\
Getting started:
  tuerillm                            Launch the interactive TUI Control Center (novice-friendly!)
  tuerillm tune Qwen/Qwen3-8B-GGUF    1-step GPU + model AutoTune (max context & max users)
  tuerillm serve Qwen/Qwen3-8B-GGUF --autotune
  tuerillm catalog                    Browse popular Chat, Omni, STT, TTS, Music, Video & BERT models
  tuerillm mcp-serve                  MCP server so AI agents can configure & manage TueriLLM
  tuerillm bench -c 1,4,16            Measure TTFT, ITL, and multi-user tok/s
  tuerillm doctor                     Verify driver, GPUs, PTX JIT, limits & security

Every config key is also an environment variable: server.port -> TLLM_SERVER_PORT.
Run `tuerillm config keys` to list them all, `tuerillm <command> --help` for details.";

#[derive(Parser)]
#[command(name = "tuerillm", version, about = ABOUT, after_help = AFTER, propagate_version = true)]
struct Cli {
    /// Config file (default: $TLLM_CONFIG, ./tuerillm.toml, ~/.config/tuerillm/config.toml, /etc/tuerillm/config.toml)
    #[arg(long, short = 'c', global = true, env = "TLLM_CONFIG")]
    config: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Launch the novice-friendly interactive TUI Control Center (default when run with no args)
    #[command(visible_aliases = ["menu", "tui", "dashboard"])]
    Ui,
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
    /// Deep GGUF tensor, mixed-quantization (UD-*), and KV-cache inspector
    Inspect {
        /// Path to a .gguf, or a Hugging Face reference
        model: String,
    },
    /// Plan GPU placement and estimate speed and user capacity
    Plan(PlanArgs),
    /// List NVIDIA GPUs and what each supports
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
    /// Print shell completions (bash, zsh, fish, powershell, elvish)
    Completions { shell: clap_complete::Shell },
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
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let cfg_path = cli.config.clone();
    rt.block_on(async move {
        match cli.cmd {
            None => {
                if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
                    tui::run(cfg_path.as_deref()).await
                } else {
                    Cli::command().print_help()?;
                    println!();
                    Ok(())
                }
            }
            Some(Cmd::Ui) => tui::run(cfg_path.as_deref()).await,
            Some(Cmd::Serve(a)) => commands::serve(cfg_path.as_deref(), *a).await,
            Some(Cmd::Tune(a)) => commands::tune(cfg_path.as_deref(), a).await,
            Some(Cmd::Catalog(a)) => commands::catalog_cmd(cfg_path.as_deref(), a).await,
            Some(Cmd::McpServe) => {
                let gpus = tllm_cuda::discover().unwrap_or_default();
                tllm_server::mcp_admin::run_stdio(cfg_path.as_deref(), gpus).await
            }
            Some(Cmd::Setup) => wizard::run(cfg_path.as_deref()).await,
            Some(Cmd::Config(c)) => cfgcmd::run(cfg_path.as_deref(), c),
            Some(Cmd::Search(a)) => commands::search(cfg_path.as_deref(), a).await,
            Some(Cmd::Pull(a)) => commands::pull(cfg_path.as_deref(), a).await,
            Some(Cmd::List) => commands::list(cfg_path.as_deref()),
            Some(Cmd::Rm { model }) => commands::rm(cfg_path.as_deref(), &model),
            Some(Cmd::Show { model }) => commands::show(cfg_path.as_deref(), &model).await,
            Some(Cmd::Inspect { model }) => ops_cli::inspect(cfg_path.as_deref(), &model).await,
            Some(Cmd::Plan(a)) => commands::plan(cfg_path.as_deref(), a).await,
            Some(Cmd::Gpus) => commands::gpus(),
            Some(Cmd::Doctor) => ops_cli::doctor(cfg_path.as_deref()),
            Some(Cmd::Ps(mut a)) => {
                a.once = true;
                ops_cli::top(cfg_path.as_deref(), a).await
            }
            Some(Cmd::Top(a)) => ops_cli::top(cfg_path.as_deref(), a).await,
            Some(Cmd::Bench(a)) => ops_cli::bench(cfg_path.as_deref(), a).await,
            Some(Cmd::Run(a)) => commands::run_chat(cfg_path.as_deref(), a).await,
            Some(Cmd::Completions { shell }) => {
                clap_complete::generate(shell, &mut Cli::command(), "tuerillm", &mut std::io::stdout());
                Ok(())
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_is_consistent_and_parses_vllm_sglang_engine_flags() {
        // `serve` only: `bench --concurrency -c` clashes with the global `--config -c` (pre-existing).
        Cli::command().find_subcommand("serve").expect("serve subcommand").clone().debug_assert();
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
}
