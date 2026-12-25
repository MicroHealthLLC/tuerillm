# TueriLLM

Fast, lean, multi-user LLM inference for NVIDIA GPUs, from Turing (T4, RTX 20xx) through Ada (L4, L40S, RTX 40xx) to Blackwell. One pure-Rust binary with an OpenAI-compatible API, tool calls, MCP, and programmatic tool calls. You configure it with flags, a config file, environment variables, or an interactive setup wizard.

> **Status (v0.1, December 2026):** the serving stack works and is tested end to end. That covers the API, scheduler, paged KV cache, sampler, tokenizer, chat templates, tool parsing, MCP, the sandbox, model download, the planner, the CLI, the wizard, and the Docker, Helm and systemd packaging.
>
> **The CUDA forward kernels for the three model families are the active milestone.** Until they land, `tuerillm serve` names the missing piece and stops; it never serves wrong output. `--backend mock` runs the whole API with a synthetic model for integration work. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Why TueriLLM

| Goal | How |
|---|---|
| **Speed** | Decode is bound by memory bandwidth, so weights stay in their stored format and are dequantized in registers. The engine loop runs on its own thread with CUDA graphs. Speculative decoding uses each model's own MTP head (NemoChonk) or draft model (Glimmer dflash). Chunked prefill keeps streams flowing while long prompts load. |
| **Quality** | No aggressive quants. Anything under about 4.5 bits per weight is refused unless you opt in. MXFP4 is allowed because NemoChonk's experts were trained in it, so serving it is lossless. Older GPUs get the same math as new ones, only slower at peak prefill. |
| **Multi-user** | Continuous batching, paged KV cache, and automatic prefix caching for shared system prompts and tool schemas. Fair round-robin scheduling across API keys, with per-key rate and concurrency limits. When a model fits on one GPU, it is replicated across the others. |
| **Older GPUs** | FP8 and FP4 models that "need Hopper or Blackwell" run on Turing, Ampere and Ada through in-register dequant paths. One PTX build is JIT-compiled per GPU, sm_75 through sm_120. |
| **Lean** | One static-ish Rust binary. No Python, no CUDA toolkit, no cuBLAS or NCCL at build or run time. `libcuda` comes from the driver. |

## Models

| Model | Repo (default variant) | Notes |
|---|---|---|
| Mistral **NemoChonk Nano** 95B-A7B | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q8_K_XL` | Hybrid gated-delta + DSA attention, 512-expert MoE (MXFP4), MTP depth 3, vision |
| Mistral **NemoChonk Flash** 422B-A24B | `ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF:MXFP4` | Same family, about 240 GB |
| Meta **Muse Glimmer 1.5** 30B | `unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0` | Dense, 3:1 sliding/global attention, softcap 20, vision, dflash draft |
| Mistral **Multimodal Embed 1B** | `AtomicChat/Mistral-Multimodal-Embed-1B-GGUF:Q8_0` | `/v1/embeddings`, Matryoshka `dimensions` |

Any GGUF on Hugging Face can be pulled. Architecture support is listed in [docs/MODELS.md](docs/MODELS.md).

## Quick start

```bash
cargo build --release            # no CUDA toolkit needed
./target/release/tuerillm setup  # menus: models, GPUs, keys, tools, limits, deployment
./target/release/tuerillm plan unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --simulate 2xL40S
./target/release/tuerillm serve
```

`plan` reads only the GGUF headers (a few MB), so you can size hardware before a 60 GB download:

```
NemoChonk-Nano-95B-A7B-Preview  on 2 x L40S
  layout           expert parallel across 2 GPUs (experts sharded, attention tensor-parallel)
  users @ 32768 ctx  87   users @ 4k ctx  256
  decode estimate  ~94 tok/s per stream, ~169 with MTP/draft speculation
```

These are bandwidth-model estimates. Measured numbers come once kernels land.

## CLI

```
tuerillm setup                         interactive wizard (quick start or full menu)
tuerillm serve [--model NAME=SOURCE] [--port] [--api-key] [--gpus] [--backend cuda|mock] [--pull-only]
tuerillm pull owner/repo[:QUANT]       resumable, sha256-verified, parallel shards, pulls MTP/draft + vision
tuerillm list | rm | show <model>
tuerillm plan <model> [--simulate 4xL4] [--context N] [--parallel tp|dp|ep|pp]
tuerillm gpus                          detected GPUs and their capabilities
tuerillm run [MODEL] [PROMPT]          chat with a running server (streams, --mcp, --show-reasoning)
tuerillm config path|show|list|keys|get|set|unset|validate|edit|init
tuerillm config model add|rm|list   config mcp add-stdio|add-http|rm|list   config key generate|add|rm|list
tuerillm completions bash|zsh|fish|powershell
```

## Configuration

Settings are layered: defaults, then the config file, then `TLLM_*` environment variables, then flags. Every key has one dotted name that works everywhere:

| File | CLI | Environment |
|---|---|---|
| `[server] port = 8080` | `tuerillm config set server.port 8080` | `TLLM_SERVER_PORT=8080` |
| `[engine] kv_cache_dtype = "fp8"` | `tuerillm config set engine.kv_cache_dtype fp8` | `TLLM_ENGINE_KV_CACHE_DTYPE=fp8` |

Run `tuerillm config keys` for the full list with descriptions, or `tuerillm config init` for a commented starter file. API keys are optional. You can set them inline (`server.api_keys`), from a file (`server.api_keys_file`, reloaded on SIGHUP), or via `TLLM_API_KEYS=team-a:sk-1,team-b:sk-2`.

## API

OpenAI-compatible: `GET /v1/models`, `POST /v1/chat/completions` (streaming, tools, `tool_choice`, `reasoning_effort`, logprobs, `stop`, `seed`, plus `top_k`/`min_p`/`repetition_penalty`), `POST /v1/completions`, `POST /v1/embeddings`. Operations endpoints: `/healthz`, `/readyz`, `/metrics` (Prometheus), `/v1/tuerillm/status`.

**Tool calls.** Client tools work like OpenAI's: the model's calls come back as `tool_calls`. Output parsing is model-native: NemoChonk's `[TOOL_CALLS]name[ARGS]{…}` and Glimmer's `<atem:invoke>` channels both map to OpenAI's shape.

**MCP.** Add `{"type":"mcp","server_label":"fs"}` (or `"*"`) to `tools`. The server offers that MCP server's tools to the model, runs the calls itself, and continues for up to 16 rounds. Both stdio and Streamable HTTP servers are supported.

**Programmatic tool calls.** With MCP tools active, the model also gets `run_code`. It writes JavaScript that calls tools in loops and filters the results. The script runs in an embedded pure-Rust engine (Boa) with no filesystem or network access, and with limits on time, loop iterations, recursion, tool calls and output size. Only the script's result goes back into the model's context.

```bash
curl localhost:8080/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{
  "model": "glimmer",
  "messages": [{"role": "user", "content": "Which files under /data changed today?"}],
  "tools": [{"type": "mcp", "server_label": "fs"}]
}'
```

## Deployment

- **Kubernetes:** `helm install llm deploy/helm/tuerillm`. It includes GPU requests, an init container that pre-pulls models, a model PVC, API keys from a Secret, startup/readiness/liveness probes, graceful drain, an optional Ingress tuned for streaming, and a ServiceMonitor.
- **Docker:** `deploy/docker/Dockerfile`, a distroless non-root image that only needs the NVIDIA Container Toolkit. `docker-compose.yml` is included.
- **VM:** `deploy/systemd/tuerillm.service`, hardened, with `reload` to rotate keys.

Details are in [docs/DEPLOY.md](docs/DEPLOY.md).

## Workspace

| Crate | Purpose |
|---|---|
| `tllm-gguf` | Zero-copy mmap GGUF reader; split files; header-only views |
| `tllm-core` | Config, model specs, GPU matrix, planner, paged KV + prefix cache, scheduler, sampler, BPE tokenizer, chat templates, tool-call parsers, engine loop |
| `tllm-hub` | Hugging Face GGUF resolve and pull |
| `tllm-cuda` | Driver-API device layer (runtime-loaded), kernel registry |
| `tllm-tools` | MCP client and hub; programmatic tool calling sandbox |
| `tllm-server` | OpenAI-compatible HTTP server |
| `tuerillm` | CLI and wizard |

"Pure Rust" means all TueriLLM code, including the GPU kernels, is Rust. Two outside pieces are not: the NVIDIA driver (`libcuda`, loaded at runtime), and `ring`, the TLS crypto library used for HTTPS model downloads, which includes some C and assembly.

## License and credits

MIT. See [LICENSE](LICENSE). Ideas and techniques come from mistral.rs, candle, Strata, Unsloth and llama.cpp/ggml; see [THIRD_PARTY.md](THIRD_PARTY.md). Model weights have their own licenses.
