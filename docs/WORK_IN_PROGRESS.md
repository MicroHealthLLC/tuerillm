# TueriLLM work in progress (resume point)

Last updated: 2026-12-30 ~02:40 UTC. `main` = `07af3d5`. Latest release: v0.16.0 (from `8f93682`); a release for `07af3d5` builds automatically.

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

## Ready to merge (tests pending)
1. **`desk-remaining` (`7d52dd7`, `wip/desk-remaining`):**
   - Chunked SSD scan for Nemotron-H prefill (parity OK, no measured speedup).
   - Inkling GPU sampling.
   - Cascade fallback-quant parity tests.
   - The Nemotron tests passed on lavapipe in a release build. The two Inkling tests (`inkling_resident_graph_matches_cpu_prefill_decode_verify_truncate`, `inkling_nvfp4_experts_resident_graph_matches_cpu_prefill_decode_verify_truncate`) were still running.
2. **`worktree-agent-a51b3b92b91758b2f` (`7bf46bb`, `wip/agent-a51b3b92b91758b2f`), GPU-only residency:**
   - GPU-only expert policy, eviction by predicted reuse, waves.
   - Dense staging ring (`crates/tllm-wgpu/src/stream.rs`).
   - Stall and CPU counters on /monitor.
   - `TLLM_EXPERT_CPU_OVERLAP=1` restores the old path.
   - 84/86 tests pass; the same two Inkling tests are unconfirmed.
   - Trace results: VRAM hit 96.6% vs 75.8% before, CPU experts 0, about half of early copies wasted (`TLLM_EXPERT_EARLY_MARGIN`).
   - Not done: Inkling dense streaming, LM-head streaming, real-GPU timing.

**Next step:** merge both into `main`, run those two Inkling tests in release mode on lavapipe (`. /tmp/lvp_env.sh` (a copy is saved at `~/tllm-ops/lvp_env.sh`), which needs the lavapipe package in `~/lvp-pkg`), then push.

## Agents in flight (restart if the machine rebooted; brief each one on its branch)

| Area | Branch / worktree | State |
|---|---|---|
| Mac and all-iGPU unified memory (desktop) | `worktree-agent-abfa010c64ce323ca` + `-uncommitted` snapshot | Whole-GGUF no-copy GPU mapping, `TLLM_WGPU_PROFILE`, UMA for AMD/Intel (`uma_mem.rs`, VK_EXT_external_memory_host). Fixes Inkling-2-Mini at 1.5 tok/s on the M4 (20 split layers). Keep out of `metal_mem.rs` conflicts. |
| Inkling-2 server round 3+ | `worktree-agent-af2ce9dbee959a5e1` + `-uncommitted` | Merged through `7cf0663`. Mini: 47.8 / 115.6 / 317.0 vs vLLM 85.5 / 254.5 / 398.0. Next: attention, fused projections, depth-mix overhead, then Small tensor parallelism. |
| Ripple-65B round 5 | `worktree-agent-aae91d5cb688da3ab` + `-uncommitted` | Prefill: bf16 all-reduce, 2-micro-batch overlap, faster attention, 5-user spec crossover, batched prefill. Now: 25.3 / 921 / 876 / 102.8 / 426.9 vs vLLM 21.8 / 1372 / 1305 / 101.8 / 508.8. |
| Nemotron Cascade-3 server round 3 | `worktree-agent-a5dd2a847fedd15a5` + `-uncommitted` | Fix the prefill regression from the frag MoE kernel (`bbf3d42`), then native Q5_0 and a tensor-core scan. Main: 126.4 / 6548 / 306.2 / 613.2 vs vLLM FP8 143.3 / 9110 / 495.1 / 1112.7 (8-user column). |
| Dory2.0 server round 2 | `worktree-agent-aa78de0cdb8d2079d` + `-uncommitted` | Reconcile `loops` with `main` (`SamplingParams.loops`, `Backend::set_seq_loops`, `TLLM_LOOPS`), and wire it into the overlapped engine path. Benchmark vs vLLM: 37.2 / 4715 / 4399 / 180.4 / 960; loop_draft 53.1 / … / 1176. |
| Glimmer | - | 4/5 columns ahead of vLLM. Single-stream needs a quiet window on llmnode3 (production). |
| Unknown older worktrees | `agent-a057ff3233f59eb24`, `agent-ae77f6fabdc41a864` | Leave them alone. |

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
