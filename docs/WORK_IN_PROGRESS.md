# TueriLLM work in progress (resume point)

Last updated: 2026-12-31 ~16:30 UTC. This is a clean stopping point before the owner's reboot. Every push to `main` builds a release.

All unfinished work is on GitHub as `wip/*` branches:
- `wip/<worktree>`: the agent's committed branch.
- `wip/<worktree>-uncommitted`: a snapshot of uncommitted edits. Restore it with `git checkout <sha> -- <files>`, or `git stash apply <sha>`.

Rules that still apply:
- Merge to `main` only after these checks pass: fmt, `clippy --workspace --all-targets -D warnings`, unit tests, and lavapipe GPU tests (`. /tmp/lvp_env.sh && TLLM_REQUIRE_GPU_TESTS=1 cargo test -p tllm-wgpu --lib`).
- After merging, fast-forward push. Never rebase `main` over merges, and never force-push.
- PTX is only regenerated on dsc-llmnode3 (`TLLM_PTX_ALL=1 bash crates/tllm-kernels/build-ptx.sh`). After regenerating, check that the `.entry` set is a superset of every parent.

## Owner decisions (follow these)
- **Desktop is GPU only.** No CPU compute when a GPU exists. Speed comes from predicting which experts and layers to load into VRAM and evict ahead of time, so the GPU never stalls.
- **Integrated GPUs** (Apple, AMD APU, Intel, Snapdragon) use unified memory. Every layer runs in the GPU graph with no split and zero-copy where possible (llama.cpp UMA style).
- **Server mode** must meet or beat vLLM on every model, measured with `scripts/live_bench.py` in five columns: single, prefill 8k, prefill 32k, 5 users, 32 users.
- **Dory2.0:** default K=4 loops on desktop and server.
- **Port, don't invent.** Use vLLM, sglang, llama.cpp, Strata, LocalMaxxer and colibri.
- **Neutrino-2 / Fermion:** dropped.

- **Parity:** every desktop model also gets an optimized server version, and every server speed-up is ported to desktop.
- **Quants:** everything at Q8/int8 and below, plus FP8 and FP4, must work and be fast. BF16 and above are not a concern.
- **Server loads every weight into GPU memory**, using multiple GPUs if needed. Desktop never computes on the CPU; it only predicts and swaps.
- **Production GPUs belong to the owner.** Testing uses only llmnode3 A5000 GPUs 0-3, with `~/gpu-locks/gpuN` and `~/vk-a5000.sh`. llmnode1's 4090Ds need the owner's approval each time.

## Production (2026-12-31)

| Model | Where | Image | Notes |
|---|---|---|---|
| NemoChonk-Flash-422B | llmnode1, 8x 4090D, TP8 | `sha-dae484f7` | restored 10:46 UTC after the overnight test window |
| Muse Glimmer 1.5 30B | llmnode2, 2x A6000, **Ora 3.1bpw, DP2**, DFlash-2, 1M ctx | `sha-19ab438b` | dsc-on-prem `8f4a57ec`, `f790a6dd`. Roll back: unsloth Q8_0, `tp2`, `sha-84d53922` |
| Nemotron Cascade-3 | llmnode2, 2x A6000, Q8_0 TP2 | `sha-01dc0c46` | |
| NemoChonk-95B | llmnode2, 4x A6000, TP4 | `sha-84d53922` | |
| Dory2.0-4B K=4 | llmnode3 GPU 4 (4090) | `sha-84d53922` | Gateway id `mh-dory2-4b`. If clients can't see it, add it to the TueriCore profile (`/config/inference-gateway`, Profiles tab). It restarted 4 times (exit 137, cause not confirmed). |
| Gemma-4 E4B | llmnode3 4090 | `sha-4d2887bd` | |

## NEXT 1: Glimmer Ora 3.1bpw speed (owner expects 4-5x today's ~45 tok/s)

**Where it is:**
- Live: 34-52 tok/s per copy.
- After `4c916cd` (smem-staged mmq_iq), measured on one A5000:
  - verify step cost dropped from ~4x to 1.6x a plain step;
  - 4 users went from 67 to 93 tok/s total;
  - DFlash single stream went from 52 to 62 tok/s (noisy).
- **`4c916cd` is not deployed yet.** Build an image from main, then bump the Glimmer chart tag.

**What limits it:**
- Plain decode is 32 tok/s, and llama.cpp gets 37 on the same file and card.
- The IQ2/IQ3 kernels are limited by grid-lookup and sign-decode arithmetic: 288-410 GB/s against 768 GB/s.
- So the 63-67 tok/s "85% of bandwidth" figure does not apply to this file.

**Path to 4-5x, in order:**
1. A persistent-CTA m=1 IQ kernel with smem grid tables, expected +10-15%. Port llama.cpp's mmvq IQ tricks to reach 37-40 plain.
2. Get the verify step to about 1.1x a plain step at k=15 (it is 1.6x now): decode the weights once and reuse them across all 16 columns.
3. Measure acceptance. Add server stats for mean accepted length and drafter ms, then tune k and try tree verification. The DFlash-2 drafter was trained on full precision, so check its acceptance on Ora against Q8.
4. Target: with 1.1x verify and about 4 accepted tokens per round, 120-150 tok/s per copy.
5. Option for the owner: a Q4_K-class file of similar size unpacks much more cheaply and would run near the bandwidth limit, at some quality cost compared with Ora.

Tools: `crates/tllm-cuda/examples/ora_type_bench.rs` (GB/s per quant type) and `glimmer_tp_batch_bench`.

## NEXT 2: unfinished branches (resume these)

| Branch | State | Next |
|---|---|---|
| `wip/agent-afb72c8a32a4397d3` (+ `-uncommitted` `fd5378b`) | Qwen3.6 / Ornith / Qwen3-Coder / LFM2.5 server batching: prompt up to 1.85x, 32 users working. A merge of main was in progress. | Finish the merge of main. Fix the ~10% single-decode drop, the 12% LFM2.5 prompt drop, and the multi-user drift (output diverges after 17-39 tokens). The agent was debugging attention: "move the dumps to run_attn". Check: 5 identical prompts at once must give identical output. |
| Inkling desktop round 4 | held | Needs a quiet A/B run on the A5000. |

## NEXT 3: performance gaps against targets

| Area | Now | Target |
|---|---|---|
| Server Inkling-2-Mini (1x A5000) | 79.8 single | 139-141 (llama.cpp Q4_K_M) |
| Server Qwen4-35B-A3B | under work | 89.3 (llama.cpp CUDA) |
| Desktop decode (A5000 Vulkan) | 59-77 on Gemma, Qwen4, Inkling | llama.cpp 92-125. The main decode kernels use only 21-31% of bandwidth. |
| Desktop prompt | 1,873 on Gemma | 7,459. Next: attention and the non-GEMM kernels. |
| Desktop Dory2 K=4 | 24.9 | ~57 on A5000; 19-20 on an M4 16 GB |
| Desktop NemoChonk-95B | 33.4 | 53-69 |
| Large-model server (Ling 3.2/3.3, MiMo, HY4, GLM-5.x, DeepSeek-V4.1) | Ling-3.2 and DeepSeek-V4.1 are on main | GLM-5.x, HY4, MiMo and Ling-3.3-flash server versions. Ling-3.3 needs multi-GPU. |
| Other GPUs | A5000 only | Use the A5000 findings to auto-tune for Apple, AMD and Intel. |

## Merged today (2026-12-31)
- `19ab438`: a single-GPU Glimmer (and each DP copy) uses the paged TP backend. It went from 1.3 to 46-49 tok/s.
- `9167543`: the Qwen3.6/Ornith desktop "garbage output" was a forced start-of-text token in the test tools. Output now matches llama.cpp on 6/6 prompts.
- `a009198`: **wgpu 29 + cooperative matrix**, with Vulkan host-memory import ported.
  - Gemma prompt went from 920 to 1,873 tok/s.
  - Small allocator blocks, so Qwen3-Coder-Next no longer runs out of VRAM.
  - Shader loop bounding off (`TLLM_WGPU_LOOP_BOUNDING=1` restores it); `TLLM_WGPU_MEMHINT`.
  - **The Metal port is compile-checked only.** The owner must test on the M4: output and speed, a model bigger than RAM, the GPU budget, memory over several model switches.
- `4c916cd`: Ora server round 3 (mmq_iq rewrite, `ora_type_bench`).
- Earlier on 2026-12-31: Ling rounds 2-3, DeepSeek-V4.1 server and desktop, Gemma-4 desktop graph, streaming parts 1-3, NemoChonk eager submit, the qwen3next head-order fix.

## Ops notes
- **GPU hosts:** `ssh dsc-llmnode2` (8x A6000, dev) and `ssh dsc-llmnode3`.
  - Production must not be touched: llmnode3 GPUs 0-4, and the embed server on llmnode3 GPU 5 (pid 259835).
  - Lock a GPU with `mkdir ~/gpu-locks/gpuN` before using it.
  - Benchmark rows go in `~/bench-results.md` on llmnode2.
- **SSH cert:** about 8 h, auto-renews. If you get "Permission denied", check `ssh-keygen -L -f ~/.ssh/id_dsc-cert.pub`, tell the owner, then clean stale `~/gpu-locks` and test servers.
- **Local disk:** about 9 GB free. Delete `target-dr/` when done. `/tmp` is tmpfs and is lost on reboot, so `/tmp/lvp_env.sh` must be recreated after a reboot.
