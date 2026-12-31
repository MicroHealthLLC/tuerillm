# TueriLLM work in progress (resume point)

Last updated: 2026-12-31 ~15:30 UTC (Glimmer Ora priority added; the full status rewrite follows once the 3 running agents merge). Previous stopping point: 2026-12-30 ~04:00 UTC. Latest published release: v0.16.0; the push of this file builds the next one.

All unfinished work is saved on GitHub as `wip/*` branches:
- `wip/<worktree>`: the agent's committed branch.
- `wip/<worktree>-uncommitted`: a snapshot of uncommitted edits, a stash-style commit. Restore it with `git stash apply <sha>`, or `git checkout <sha> -- <files>`.

Rules that still apply:
- Merge to `main` only after these checks pass: fmt, `clippy --workspace -D warnings`, unit tests, and the GPU tests.
- After merging, fast-forward push. Never rebase `main` over merges, and never force-push.
- PTX is only regenerated on dsc-llmnode3 (`TLLM_PTX_ALL=1 bash crates/tllm-kernels/build-ptx.sh`). After regenerating, verify the entry set is a superset of both sides.

## TOP PRIORITY: Glimmer Ora 3.1bpw single-GPU speed (target 4-5x today)

**Production, as of 2026-12-31 15:27 UTC** (dsc-on-prem `8f4a57ec`, `f790a6dd`):
- Model: `oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF@ae6a0c8f:3.1bpw`.
- Two copies (`--parallel dp2`), one per RTX A6000 on ubuntu22-rke2-gpu-w3.
- Image `sha-19ab438b`. Each copy uses the paged TP1 backend, the default for one GPU since `19ab438`.
- DFlash-2 drafter, specTokens 15.
- Each copy has a 1.22M-token FP8 KV pool, which allows the full 1,048,576-token context.
- Roll back by setting the chart to the unsloth Q8_0 file, `tp2` and image `sha-84d53922`.

**Measured:**

| Setup | Result |
|---|---|
| Live A6000 | 33.9 tok/s (52-token answer), 51.9 tok/s (512-token answer) |
| A5000 test | 32-49 tok/s at one user; about 68 tok/s total at 4 users |
| Old Q8 split across 2 GPUs (`tp2`) | about 62-100 tok/s live |

**Why 4-5x is the right target:**
- About 10.5 GB of weights are read per token (the 10.74 GB file minus the embedding table).
- An A6000 or A5000 reads 768 GB/s, so plain decode is capped near 73 tok/s.
- At 85-90% of bandwidth (llama.cpp-class kernels), that is 63-67 tok/s.
- There is no cross-GPU traffic, because each copy runs on one GPU.
- Checking 16 drafted tokens at once should cost about 1.1x one plain step, if the small-batch kernels stay limited by memory bandwidth.
- With about 3-4 drafted tokens accepted per round, that gives **180-220 tok/s per copy**, versus about 45 now.

**Plan, in order. Measure first; port llama.cpp and vLLM kernels, don't invent:**
1. Measure on an A5000 with `TLLM_STEP_PROFILE=1`, `--speculative off`:
   - plain decode tok/s;
   - effective GB/s per kernel, by quant type (IQ2_XS, IQ3_XXS/S, IQ4_XS, Q4_K-Q6_K mix);
   - the gap to 85% of bandwidth.
2. Measure the drafting round:
   - verify-step cost against plain-step cost at k=3/7/15;
   - mean accepted length;
   - drafter ms;
   - host gaps between steps.
3. Get plain decode to at least 85% of bandwidth:
   - native mmvq for every type in the file (llama.cpp `mmvq` structure);
   - fuse norm, RoPE and the KV write;
   - one CUDA graph per step.
4. Make verification cheap:
   - multi-column mmvq for up to 8 columns, mmq above that, for each IQ type;
   - the whole drafting round (draft, verify, accept) in a CUDA graph.
5. Improve acceptance:
   - check how well the DFlash-2 drafter matches the Ora quant, compared with Q8;
   - adapt k to the accepted rate;
   - try tree verification (the selector already exists).
6. Batching per copy (each copy takes about half the traffic): 5 and 32 users against vLLM.

**Owner:** agent `adeea605fd2a8a4ca` (Ora server round 3) has this target. Test only on llmnode3 A5000 GPUs 0-3, with the lock directories.

## Owner decisions (follow these)
- **Desktop is GPU only.** No CPU compute when a GPU exists. Speed comes from predicting which experts and layers to load into VRAM and evict ahead of time, so the GPU never stalls.
- **Integrated GPUs** (Apple, AMD APU, Intel, Snapdragon) use unified memory. Every layer runs in the GPU graph with no split and zero-copy where possible (llama.cpp UMA style).
- **Server mode** must meet or beat vLLM on every model, measured with `scripts/live_bench.py` in five columns: single, prefill 8k, prefill 32k, 5 users, 32 users.
- **Dory2.0:** default K=4 loops on desktop and server.
- **Port, don't invent.** Use vLLM, sglang, llama.cpp, Strata, LocalMaxxer and colibri.
- **Neutrino-2 / Fermion:** dropped.

## Merged at this stopping point (2026-12-30 ~04:00 UTC)
- **Desktop GPU-only round** (CI green on `ce82430`, including lavapipe GPU tests):
  - GPU-only expert policy with predicted-reuse eviction and waves; `TLLM_EXPERT_CPU_OVERLAP=1` restores the old CPU overlap.
  - Dense staging ring (`crates/tllm-wgpu/src/stream.rs`).
  - Stall and CPU counters on /monitor.
  - Inkling GPU sampling; Nemotron-H chunked SSD scan (`TLLM_WGPU_SSD_CHUNK`).
  - Unified-memory file views (`file_views.rs`, `wview.rs`, `uma_mem.rs`): Metal no-copy whole-GGUF mapping; AMD/Intel iGPU one-upload; `TLLM_WGPU_FILE_VIEWS`, `TLLM_WGPU_FORCE_UMA`, `TLLM_WGPU_UMA_BUDGET_GIB`.
  - `TLLM_WGPU_PROFILE=1` per-token profile.
- **Dory2.0 server** (`5498ca0`):
  - CUDA backend with `--loops` (default K=4) and loop_draft.
  - Matches vLLM greedy output at K=1..4.
  - BF16 K=4: 55.9 / 3299 / 3111 / 189.2 / 594 vs vLLM 37.2 / 4715 / 4399 / 180.4 / 960.
- **Ripple-65B round 5:**
  - Bulk multi-sequence prefill (`TLLM_BULK_PREFILL=0` disables it).
  - Q8 SM-push ring for TP2.
  - DFlash cap at 2 or fewer live sequences.
  - Now: 25.1 / 969 / 920 / 98.4 / 459.4 (DFlash single 108.0) vs vLLM 21.8 / 1372 / 1305 / 101.8 / 508.8.

## Open desktop items
- **Not yet measured on real hardware:** the Mac/iGPU path.
  - On the M4, run with `TLLM_WGPU_PROFILE=1`.
  - Expect `GPU graph (file-mapped, unified memory) · CPU layers 0` and `host_turns=0`.
- **Vulkan zero-copy import** (`VK_EXT_external_memory_host`) is not available through wgpu.
- **NVFP4 expert banks** are still copied on Metal (per-expert scale tail).
- **No prefetch hints on the file-view path** (`expert_predict.rs` is unused there).
- **Inkling dense layers and the LM head** don't stream through the ring.
- **GPU-only trace:** about half of the early copies are wasted; tune `TLLM_EXPERT_EARLY_MARGIN` on real PCIe.
- **Dory2 desktop:** K=4 prefill of 8 or more tokens segfaulted lavapipe with tiled GEMM (`TLLM_WGPU_NO_GEMM=1`).

## Server agents still in flight (restart on their branches if lost)

| Area | Branch / worktree | Next |
|---|---|---|
| Inkling-2 | `worktree-agent-af2ce9dbee959a5e1` (`wip/...-uncommitted` snapshot) | Mini at 47.8 / 115.6 / 317.0 vs vLLM 85.5 / 254.5 / 398.0. Next: attention, fused projections, depth-mix overhead; then Small with tensor parallelism. |
| Nemotron Cascade-3 | `worktree-agent-a5dd2a847fedd15a5` (`wip/...-uncommitted`) | Fix the prefill regression from the frag MoE kernel (`bbf3d42`), native Q5_0, tensor-core scan. Main: 126.4 / 6548 / 306.2 / 613.2 vs vLLM 143.3 / 9110 / 495.1 / 1112.7. |
| Ripple-65B round 6 | `worktree-agent-aae91d5cb688da3ab` | int8 tensor-core prefill GEMM for Q4_K, two-micro-batch all-reduce overlap, faster B=32 decode. |
| Dory2 server round 3 | `worktree-agent-aa78de0cdb8d2079d` | Prefill (chunked tensor-core scan, int8 GEMM, adapter fusion), int8 mma GEMV for m<=32, loop_draft at 5 users, NVFP4 kernels. |
| Glimmer | Ora 3.1bpw dp2 in production; agent `adeea605fd2a8a4ca` | See TOP PRIORITY: 180-220 tok/s per copy target. |

## Still to do after that
- Add Inkling-2 Mini/Small, Ripple-65B, Nemotron Cascade-3 and Dory2.0 to the README performance tables once each beats vLLM.
- Inkling-2-Small: tensor parallelism plus an 8-GPU vLLM baseline window.
- Restore NemoChonk-Nano-95B when done: `kubectl uncordon ubuntu22-rke2-gpu-w3`. The spec is in `~/tllm-ops/vllm-nemochonk.deploy.yaml`; see `~/tllm-ops/NOTES.txt`.
- Desktop: real-GPU numbers come from the owner's Mac (`/monitor` screenshot). Vulkan does not work on dsc-llmnode2 (compute-only driver). Recheck whether it did run briefly during the reverted test install.
- Dory2.0 desktop K=4 prefill of 8 or more tokens segfaulted lavapipe with tiled GEMM; `TLLM_WGPU_NO_GEMM=1` is the workaround. Verify on real hardware.

## Ops notes
- **GPU hosts:** `ssh dsc-llmnode2` (8x A6000, dev) and `ssh dsc-llmnode3`.
  - Production must not be touched: llmnode3 GPUs 0-4, and the embed server on llmnode3 GPU 5 (pid 259835).
  - Lock a GPU with `mkdir ~/gpu-locks/gpuN` before using it.
  - Benchmark rows go in `~/bench-results.md` on llmnode2.
- **SSH cert:** about 8 h, auto-renews. If you get "Permission denied", check `ssh-keygen -L -f ~/.ssh/id_dsc-cert.pub`, tell the owner, then clean stale `~/gpu-locks` and test servers.
- **Local disk:** about 9 GB free. Delete `target-dr/` when done. `/tmp` is tmpfs and is lost on reboot, so `/tmp/lvp_env.sh` must be recreated after a reboot.
