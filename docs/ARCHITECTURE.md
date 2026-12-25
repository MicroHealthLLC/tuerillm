# Architecture

```
HTTP (axum) ──► auth / limits ──► chat template ──► tokenizer ──► EngineHandle (channel)
                                                                       │
             SSE ◄── tool parser ◄── stop matcher ◄── detokenizer ◄────┤  per-replica OS thread:
                                                                       │  scheduler → backend.forward → sampler
MCP hub / run_code sandbox ◄── server-side tool loop                   │  paged KV + prefix cache
```

- **One engine thread per replica.** The hot loop never shares a runtime with HTTP work. Requests arrive over a channel, and tokens go back over per-request channels. A disconnected client frees its sequence on the next step.
- **Scheduler.** Each step has a token budget. Decodes go first, then partial prefills, then new admissions round-robin per tenant. If KV runs out, the newest sequence is preempted and recomputed (the prefix cache usually restores it), and nothing new is admitted that step.
- **KV cache.** Fixed blocks with content-hash chains for full blocks. Freed hashed blocks stay cached in LRU order until the pool needs them. Linear-attention (gated delta) state is per sequence and constant-size; the backend releases it on `Backend::release`.
- **Backend trait.** `forward(items) -> logits rows`, `embed`, `release`. The CUDA backend implements it per model family. The mock backend makes API tests deterministic.
- **Planner.** Picks DP, TP, EP, PP or tiered experts from weight sizes (read from GGUF headers), per-GPU budgets, PCIe generation and host RAM. It estimates single-stream decode as bytes per token over effective bandwidth, plus inter-GPU collective latency.
- **Kernels.** Rust compiled to PTX and JIT-compiled per device, so one artifact covers sm_75 to sm_120. Each weight format has a per-architecture path (see `crates/tllm-cuda/src/backend.rs` and `crates/tllm-core/src/gpu.rs`).
