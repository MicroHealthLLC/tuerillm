# Unified `TLLM-W4` / `TLLM-W8` Cross-Vendor Compute Architecture

This document replaces the per-model, per-format inline-PTX kernel sprawl (`crates/tllm-kernels/src/kernels/`, ~38k LOC across 30 files + duplicated WGSL shaders) with **two canonical hardware-native compute formats** and **real vendor-compiled kernel libraries** across NVIDIA, Apple Silicon, AMD, and Intel.

## Core Principle: Decouple Storage Format from Compute Format

Models are stored and downloaded in **any** GGUF / safetensors format (`IQ1*`, `IQ2*`, `IQ3*`, `IQ4*`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `MXFP4`, `NVFP4`, `BF16`, `F16`). At load time, a single GPU repack pass (~200 ms for a 30B model) converts every 2-D and MoE weight matrix into one of **two** canonical compute layouts:

| Canonical Format | Source Quant Formats | Group Size | Bit Exactness |
|---|---|---|---|
| **`TLLM-W4`** (4-bit tile + `f16` scale + optional `f16` min + `LutKind`) | `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q4_0`, `Q4_1`, `Q4_K`, `MXFP4`, `NVFP4` | 32 | **100% lossless** via `LutKind` (`Linear`, `Iq3Xxs`, `Iq4Nl`, `Iq2`, `Mxfp4`) |
| **`TLLM-W8`** (8-bit tile + `f16` scale) | `Q5_K`, `Q6_K`, `Q8_0`, `BF16`, `F16` (optionally `FP8` on `sm_89+`/RDNA3+/Xe2) | 32 | Lossless (`Q8_0`, `Q5_K`/`Q6_K` exact in `i8`) |

### Why 4-bit + `LutKind` Covers Every 2/3/4-bit Quant Losslessly
- `IQ3_S` has 8 magnitudes `{1,3,5,7,9,11,13,15}` -> exact linear `2*q4 - 15` (`LutKind::Linear`, zero LUT).
- `Q4_0` -> exact linear `q4 - 8` (`LutKind::Linear`).
- `Q4_K` / `Q4_1` -> exact affine `q4 * s - m` (`LutKind::Linear` + `mins` plane).
- `IQ3_XXS` has 16 signed values `{±4, ±12, ±20, ±28, ±36, ±44, ±52, ±62}` (`LutKind::Iq3Xxs`, exact 16-entry table).
- `IQ4_XS` / `IQ4_NL` have 16 signed integer values (`LutKind::Iq4Nl`, exact 16-entry table).
- `IQ2_XXS` / `IQ2_XS` / `IQ2_S` share the exact same 6 signed values `{-43, -25, -8, +8, +25, +43}` (`LutKind::Iq2`, exact 16-entry table).
- `MXFP4` has 16 E2M1 values; multiplying by 2 yields exact integers `{0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}` (`LutKind::Mxfp4`, `scale *= 0.5`).

Because all values are integers in `[-128, 127]`, converting a 4-bit code to `f16` uses only integer `prmt` + magic `0x6400_6400` exponent bias + `hsub2(1152.0)` — **zero shared-memory LUTs, zero branches, zero rounding error**.

## `TLLM-W4` Binary Tile Layout (NVIDIA Marlin `m16n8k16`)

Matrix `W` of shape `[n_out, n_in]` (`K = ceil(n_in / 16) * 16`, `N = ceil(n_out / 64) * 64`):

- **`q4` buffer**: `[K/16, N/64, 32]` of `uint4` (512 B per `[16, 64]` slab).
  - For warp lane `l` in `0..32` (`group = l >> 2` in `0..7`, `tid = l & 3` in `0..3`):
    - Word `p` in `0..3` of `uint4` packs two `n8` tiles (`j = 2*p`, `j = 2*p+1`):
      - `u_even = w`, `u_odd = w >> 8`
      - For tile `j`, output column is `n = n0 + 8*j + group`, and the 4 nibbles correspond to input indices `k0 = 2*tid`, `k1 = 2*tid+1`, `k2 = 2*tid+8`, `k3 = 2*tid+9`:
        - bits `0..3`: `k0`, bits `4..7`: `k2`, bits `16..19`: `k1`, bits `20..23`: `k3`.
  - One warp issues a single contiguous 512 B `ld.global.nc.v4.u32` (4 coalesced 128 B cache lines) and feeds `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` directly — **zero weight smem, zero `ldmatrix`, zero shuffle**.
- **`scales` buffer**: `[ceil(K/32), N/64, 8]` of `uint4` (128 B per `[32, 64]` group, indexed by `[kg, nb, group]`, each `uint4` holds 8 `f16` scales for `j = 0..7`). All 4 threads sharing `group` hit L1 broadcast in 1 transaction.
- **`mins` buffer** (optional, `Q4_K`/`Q4_1` only): identical shape to `scales`.

## Cross-Vendor Kernel Contract

```text
kernels/
  common/w4_w8_spec.h      # Shared binary layout, LutKind enum, exact LUT16 tables
  cuda/                    # nvcc 13.0 -> prebuilt PTX/cubin (sm_75, 80, 86, 89, 90, 120)
    tllm_w4_marlin.cu      # GPU repack + Marlin W4A16 GEMV/GEMM (m=1..128) + Split-K
    build.sh               # Rebuilds PTX/cubin in seconds via local nvcc or Docker image
  metal/                   # xcrun metal (Apple Silicon M1-M5, simdgroup_matrix, UMA zero-copy)
    tllm_w4_w8.metal       # Unified W4/W8 kernel contract (planned)
  hip/                     # hipcc (AMD RDNA3/4 WMMA, CDNA2/3 MFMA)
    tllm_w4_w8.hip         # Unified W4/W8 kernel contract (planned)
  vulkan/                  # glslangValidator -> SPIR-V (Intel Arc/Xe2 DPAS + AMD)
    tllm_w4_w8.comp        # VK_KHR_cooperative_matrix + integer dot product (planned)
```

## Compute-vs-DRAM Roofline (RTX A5000, 768 GB/s DRAM, 222 TFLOPS FP16 Tensor Core)

At `m = 16` on `Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf` (`~26.4B` IQ2/3/4 weights):
- `W4A16` compute: `26.4B * 16 * 2 = 845 GFLOPs` -> **3.8 ms** at 222 TFLOPS.
- `W4A16` weight read (`~14.85 GB`): **19.3 ms** theoretical at 768 GB/s (**~21-22 ms** at 90% HBM).
- Therefore **one single `W4A16` Tensor Core kernel is 100% DRAM-bound from `m = 1` through `m = 64`** — zero `ActQ8` activation quantization, higher accuracy (FP16 activations), and identical ~22 ms latency across single-user decode and DFlash-2 `k=15` verify.

## Priority 14-Model Optimization Roster (Owner Mandate)

Every optimization effort targets **these 14 models first** — both **server** (multi-user + single-user, meeting/beating vLLM, Strata, llama.cpp at the GPU DRAM bandwidth ceiling) and **desktop** (including **low-memory / overflow** via unified-memory zero-copy + overlapped expert streaming on the exact same `W4`/`W8` bytes):

| Model | Arch | Shared Kernel Families | Notes |
|---|---|---|---|
| **Dory2 4B** | `Dory2` | Linear + DeltaProduct + NoPE Attn + SqReLU + Loop-Draft (K=4) | Default K=4 |
| **Gemma 4** | `Gemma4` | Linear + Dual-dim Attn/KV-share + PLE | Server + Desktop |
| **Nemotron Cascade** | `NemotronH` | Linear + Grouped MoE + Mamba2 SSD + Attn | Hybrid MoE |
| **Qwen4 35B-A3B** | `Qwen4` | Linear + Grouped MoE + Gated DeltaNet + QSA Sparse Attn | Hybrid MoE |
| **Ripple 65B** | `Ripple` | Linear + Peri-norm SWA/NoPE Attn | Dense 80L |
| **Inkling2 Small** | `Inkling2` | Linear + Grouped MoE + RelBias Attn + Depth-Attn + SiTU-GLU | Looped MoE |
| **Inkling2 Mini** | `Inkling2` | Linear + Grouped MoE + RelBias Attn + Depth-Attn + SiTU-GLU | Looped MoE |
| **NemoChonk 95B** | `NemoChonk` | Linear + Grouped MoE + Hybrid Attn/SSM | Low-mem desktop streaming |
| **NemoChonk 422B** | `NemoChonk` | Linear + Grouped MoE + Hybrid Attn/SSM | Multi-GPU + low-mem streaming |
| **MH Muse Glimmer 1.5** | `MuseGlimmer` | Linear + SWA/Global Attn + DFlash-2 Spec | Ora 3.1bpw + Q8_0 |
| **GLM-5.3-Flash** | `Glm5` | Linear + Grouped MoE + MLA + KDA + Indexer + 4-stream HC | `glm5-next` |
| **Ling-3.3-Flash** | `Ling` | Linear + Grouped MoE + KDA + Absorbed MLA | `inclusionAI/Ling-3.3-flash` |
| **DeepSeek-V4.1-Flash** | `DeepSeek41` | Linear + Grouped MoE + MQA-512 + 4-stream Sinkhorn HC | `deepseek-ai/DeepSeek-V4.1-Flash-1214` |
| **Hy4.1-Flash** | `Hy4` | Linear + Latent Grouped MoE + MLA/SWA/Indexer + HC | `tencent/Hy4.1-flash` |

### The 5 Shared Kernel Families (Instead of 14 Bespoke Backends)
1. **Canonical `W4`/`W8` Dense Linear** (`Marlin W4A16` + `W8`, `m=1..128` + prefill) — **14/14 models**.
2. **Canonical `W4`/`W8` Grouped MoE** (fused router-sort + `top-k` grouped `W4A16`/`W8` + overlapped low-memory expert arena streaming using the exact same `W4`/`W8` bytes on disk/RAM/VRAM) — **10/14 models**.
3. **Attention** (Paged GQA/SWA/NoPE + Absorbed MLA/MQA + Sparse Indexer/QSA) — **14/14 models**.
4. **Linear Recurrence / SSM** (Gated DeltaNet / DeltaProduct / KDA / Mamba2 SSD) — **7/14 models**.
5. **Norm / Hyper-Connections / Speculative Head** (RMSNorm, Sinkhorn 4-stream HC, RoPE, SiTU/SwiGLU/SqReLU, DFlash-2 / MTP / loop-draft) — **14/14 models**.

## Verified A5000 Roofline & Live `tuerillm serve` Results (710 GB/s Measured DRAM Ceiling)

### Kernel Roofline (`nvcc 13.0`, A5000 24 GB)
- **`TLLM-W4` (`cs`, `occ=6` non-affine / `occ=5` affine, 0 spills)**:
  - `Ora 3.1bpw` (`10159 MB -> 15454 MB`): `m=1` **25.65 ms** (`IQ3_S` **621 GB/s = 87.5%**), `m=4` **26.02 ms**, `m=8` **26.55 ms**, `m=16` **28.59 ms** (`IQ3_S` **586 GB/s = 82.5%**), `m=32` **37.85 ms**.
  - `UD-Q4_K_XL` (`100% Q4_K`, `14911 MB -> 16568 MB`, `1.111x`): `m=1` **26.37 ms (628 GB/s = 88.5%)**, `m=4` **26.68 ms (621 GB/s)**, `m=8` **26.81 ms (618 GB/s)**, `m=16` **27.67 ms (599 GB/s)**, `m=32` **38.13 ms**.
  - Direct GPU repack for all 9 formats (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_S`, `IQ3_XXS`, `IQ4_XS`, `Q4_0`, `Q4_K`, `MXFP4`): **9/9 verified** + real `Ora 3.1bpw` tensors (`m=1..144`, incl. `output.weight` `6656x202048`) **100% passed**.
- **`TLLM-Compact-U8 Q4_K` (`148 B / 256 wt = 1.028x` raw, 0 spills, saves 1.24 GB on 30B vs `TLLM-W4`)**:
  - `UD-Q4_K_XL` (`15325 MB`): `m=1` **25.48 ms** (`eff 585 GB/s`, `phys 601`), `m=4` **25.63 ms**, `m=8` **25.91 ms**, `m=16` **26.99 ms** (`-0.68..-1.05 ms` faster than `TLLM-W4` across `m=1..16`).
- **`TLLM-W8` (`Q8_0`, `1.000x` VRAM, 0 extra bytes)**:
  - `m=1` **648 GB/s (91.3%)**, `m=4` **650 GB/s (91.6%)**, `m=8` **638 GB/s (89.9%)**, `m=16` **602 GB/s (84.8%)**.
- **`TLLM-W4` Grouped MoE (`tllm_w4_moe_sort` + `BM=16` `tllm_w4_moe_grp_*`)**:
  - Pair `Q4_K` (`n_exp=8, top_k=2, m=4, n_out=70`): **OK (`rel rms 2.927e-4`)**.
  - Grouped `BM=16` vs pair ref: **bit-exact (`rel rms 0.000e0`)**.

### Live `tuerillm serve` A/B (Greedy `temp=0`, exact output match, `DFlash-2 k=15`)
| Model | Config | Legacy | Canonical Engine | Win |
|---|---|---|---|---|
| `Muse-Glimmer-1.5-30B-Ora-3.1bpw` | TP1 (1× A5000) | `51.3 tok/s` (`verify=41.12ms`) | **`65.3 tok/s`** (`verify=36.66ms`, `draft=5.45ms`, `acc=2.988`, `TLLM-W4`) | **`+27.3%` (`-4.46 ms` verify)** |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` | TP1 (1× A5000) | `64.1 tok/s` (`verify=32.13ms`) | **`72.0 tok/s`** (`verify=32.01ms`, `draft=5.75ms`, `acc=2.988`, `extra=395MB`, `32.7k` KV, `Compact-U8`) | **`+12.3%` + `4×` KV vs `W4`** |
| `Muse-Glimmer-1.5-30B-Q8_0` | TP2 (2× A5000) | `verify=31.94ms`, `draft=6.46ms` (`38.40ms/rnd`) | **`verify=29.72ms`**, `draft=5.40-5.47ms` (**`35.19ms/rnd`**, `extra=0MB`, `130.9k` KV, `TLLM-W8`) | **`-2.22 ms` verify (`+9.1%`/rnd)** |
| `Muse-Glimmer-1.5-30B-Q8_0` + `dflash-Q8` | TP2 (2× A5000) | hung at 100% GPU | **`69.9 tok/s`** (`TLLM_DFLASH_DEV_WALK=0`, `verify=29.89ms`, `draft=6.66ms`, `acc=2.731`) | Hang isolated to `SpecK` device walk |
| `LFM2.5-8B-A1B-Q4_K_M` | TP1 (1× A5000) | `154.4 tok/s` plain | **`161.2 tok/s`** plain (`repacked=62` dense in `2.8 ms`) | **`+4.4%` dense-only** |
| `LFM2.5-8B-A1B-Q8_0` | TP1 (1× A5000) | `194.2 tok/s` plain | `183.6 tok/s` plain (`repacked=67` dense in `13.7 ms`) | `cast_actq8` overhead on small 8B `m=1` |

### Confirmed `TLLM_STEP_PROFILE=10` Bottlenecks (Next Speed Wave)
- `UD-Q4_K_XL` `t_n=1` (`33.72 ms`): `Compact-U8` GEMVs = `27.75 ms` (`lm_head` = `1.22 ms` = **620 GB/s = 87.3% ceiling!**), non-GEMV overhead = `5.97 ms` (`gate_quant+attn 2.74`, `ffn_norm_quant 0.97`, `ffn_ar 0.94` on TP1, `split_rope 0.48`, `swiglu_quant 0.46`).
- `DFlash-2` drafter (`5.4–8.2 ms`): wired `Compact-U8`/`W8` repack in `dflash.rs` (pending `task-1056`).
- `Qwen3.6-35B-A3B-UD-Q4_K_XL` & `Ornith-1.5-35B-Q4_K_M`: planner correctly chooses `TieredExperts`, but `Qwen35Backend::load` ignores `vram_expert_bytes` and OOMs on 24 GB GPU — wiring `ExpertBank` into `qwen35.rs` is required for low-memory desktop/server.

## Next Milestones
1. Verify live `task-1056` (`dflash.rs` repack + `qwen35.rs` `LFM2.5` + `qwen4.rs`).
2. Add `TieredExperts` / `ExpertBank` streaming to `qwen35.rs` so `Qwen3.6-35B` and `Ornith-35B` run cleanly on 24 GB and low-mem desktop GPUs using canonical `W4`/`Compact-U8`/`W8` bytes.
3. Wire `CanonicalLinear` into `dory2.rs`, `gemma.rs`, `ling.rs`, `nemotron_h.rs`, and wire `tllm_w4_moe.cu` (`BM=16` grouped) into MoE backends.
4. Fuse `f32 -> f16` activation cast + `TP=1` `post_ffn_norm`/`ffn_ar` in `glimmer_tp.rs` to reclaim `~3.5–4.5 ms/round`.
5. Implement matching `TLLM-W4`/`Compact-U8`/`W8` kernels in `kernels/metal/`, `kernels/hip/`, and `kernels/vulkan/`.
