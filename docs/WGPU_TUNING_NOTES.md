# Desktop (`tllm-wgpu`) tuning notes: NemoChonk-Nano-95B and MiMo-V2.6-Flash on one A5000

Every entry says what bounded the step, so the same change can be judged on Apple, AMD and Intel GPUs.
Measured on an RTX A5000 (24 GB, PCIe 4.0 x16, Vulkan through wgpu), real-text prefill, greedy decode.

## How to profile

* `TLLM_WGPU_PROFILE=1`: one line per forward step: `gpu_submit`, `gpu_wait` (blocking GPU waits, includes the final
  sample readback), `host_turns` (split-MoE readbacks plus routing/arena work, GPU time of the segment included),
  `other` (command recording on the host).
* `TLLM_WGPU_PROFILE=kernels` (now also in the NemoChonk graph): per-dispatch GPU time through timestamp queries. Each
  dispatch gets its own compute pass, so small kernels look slower than they are (pass boundary), big ones are exact.
* `examples/gen_bench` (pp/tg like `llama-bench`, `TLLM_BENCH_TEXT=<file>` for real routing), `examples/probe` (greedy sample).

## Speed-ups and why they helped

| Change | Where | Effect | Bound that moved |
| --- | --- | --- | --- |
| Eager submit of each split MoE layer during decode (`TLLM_WGPU_NO_EAGER_SUBMIT=1` turns it off) | NemoChonk graph | tg128 18.3 -> 33.2 tok/s (with the faster IQ kernels), 25.4 -> 27.8 with the old ones | latency / dispatch bound |
| IQ2/IQ1 expert kernels: grid tables in workgroup memory, lane-per-8-weights (landed on main by another agent; measured here before and after) | all i-quant models | IQ2_XXS `mul_mat_id` 556 us -> about 105 us per call; tg 16 -> 25 -> 33 | ALU / local-memory bound, not bandwidth |
| Kernel timers in the NemoChonk graph | profiling only | found the two items above | n/a |

### Why each helped

* **Eager submit.** A split layer needs a host turn: route on the GPU, read it back, copy missing experts, then run
  them. The old code recorded everything up to the next split layer before the next submit, so the GPU sat idle while
  the host encoded about 2 layers (host `other` 7-9 ms per token). Submitting right after the layer's experts lets the
  host record the next layers while the GPU executes. It costs one extra submit per split layer (about 30 us). It
  matters more the faster the kernels are: with slow kernels the host hid behind GPU time anyway, with fast kernels it
  became the critical path. On Apple and Intel (cheaper submits, unified memory) the same split should help; on AMD the
  submit cost is similar to NVIDIA.
* **i-quant kernels.** `const` lookup arrays indexed with a runtime value are lowered by naga to a function-local array
  that is initialised on every use: each invocation copied 2 KB before decoding 32 weights, so the kernel ran at about
  6 GB/s of weights. Filling a workgroup-memory copy once per workgroup (and doing enough rows per workgroup to
  amortise it) removes the copy; the kernel then becomes ALU / local-memory bound (50-100 GB/s, then 430 GB/s with
  lane-per-8-weights coalesced loads). Any backend that goes through naga hits the same trap (Metal, DX12 and Vulkan
  alike): keep tables in workgroup or storage memory.
* **Larger prefill chunk (already on main, 128 -> 512).** A chunk streams every expert of a split layer once, so the
  PCIe traffic per token falls with the chunk. This is why MiMo prefill is copy bound (see below) and wants the largest
  chunk the scratch allows.

## NemoChonk-Nano-95B UD-IQ2_XXS (26.7 GB, 17 of 28 MoE layers split, 384 expert slots per split layer)

Remaining decode time (about 30 ms per token): 0.9 ms submit, 10 ms final GPU wait, 14.5 ms host turns (17 syncs, GPU
work inside), 4.6 ms host recording. Kernel sum 23 ms with timed passes: Q5_K matvec 5.4 ms (138 dispatches, the LM
head alone is 553 MB), IQ2_XXS/XS/S/IQ1_S `mul_mat_id` 6.3 ms, Q8_0 matvec 2 ms in 144 tiny dispatches, hyper-connection
1.4 ms in 73 dispatches. So the step is now GPU-kernel / dispatch bound, not copy bound: expert hit rate 91.7 %, 491
demand stalls totalling 1.0 s over 1280 tokens (0.8 ms per token), 0 layers or experts on the CPU.

Next steps in order of expected gain: (1) move the NemoChonk split path onto the host expert tier of
`host_tier.rs` (single command buffer per token, misses read over PCIe), which removes the 17 syncs; (2) fuse the GDP
projections (6 matvecs reading the same input) and the per-layer hyper-connection reads; (3) a Q5_K matvec that reaches
the bandwidth the IQ kernels now reach (60 us per 6.5 MB, about 100 GB/s).

## MiMo-V2.6-Flash Q2_K (126 GB)

Goes through the generic graph, so it already uses the expert arena (47 split layers, 37 slots per layer at 22 GiB,
GPU-only). Per decoded token 47 layers x 8 experts x 8.3 MB = 3.1 GB of expert bytes are needed, and a 37-slot arena
holds 14 % of the experts: decode is copy bound (PCIe plus the host memcpy of `write_buffer`) and prefill is copy bound
per chunk (every chunk touches all 256 experts of every layer, about 100 GB of transfers, so only a larger chunk
helps). Memory warning for shared nodes: the new host tier mirrors every expert bank into pinned host memory (126 GB for
MiMo, `TLLM_HOST_TIER=0` keeps the page-cache based arena path used for the numbers here).

Measured (A5000, 22 GiB budget, `TLLM_HOST_TIER=0`, `TLLM_BENCH_RAM_GIB=8`, real-text prefill): arena hit rate 38 %,
`pred_recall` 0.13, 0 CPU layers. The page cache could not keep the 126 GB file on the shared 251 GB node, so every
miss was a disk read through ZFS (0.3 GB/s): pp512 1.4 tok/s, tg 0.37 tok/s. An earlier run on the same node while the
file was still cached reached tg64 2.4 tok/s, pp512 1.4 tok/s (chunk 128). With enough free RAM for the whole file
the PCIe bound is 3.1 GB x (1 - hit rate) per token, i.e. about 5 tok/s at 20 GB/s; the host tier (pinned mirror of
every bank, misses read over PCIe by the kernel) is the path to remove the copy stall, at 126 GB of pinned RAM.
