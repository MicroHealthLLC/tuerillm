# TueriLLM work in progress (resume point)

Last updated: 2026-12-30 ~04:00 UTC: logical stopping point. Latest published release: v0.16.0; the push of this file builds the next one.

All unfinished work is saved on GitHub as `wip/*` branches:
- `wip/<worktree>`: the agent's committed branch.
- `wip/<worktree>-uncommitted`: a snapshot of uncommitted edits, a stash-style commit. Restore it with `git stash apply <sha>`, or `git checkout <sha> -- <files>`.

Rules that still apply:
- Merge to `main` only after these checks pass: fmt, `clippy --workspace -D warnings`, unit tests, and the GPU tests.
- After merging, fast-forward push. Never rebase `main` over merges, and never force-push.
- PTX is only regenerated on dsc-llmnode3 (`TLLM_PTX_ALL=1 bash crates/tllm-kernels/build-ptx.sh`). After regenerating, verify the entry set is a superset of both sides.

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
| Glimmer | - | Single-stream needs a quiet window on llmnode3. |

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
