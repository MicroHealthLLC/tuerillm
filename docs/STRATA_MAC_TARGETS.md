# Strata Mac performance targets (research notes)

Researched 2026-12-30 from public pages only. Anything not confirmed on a primary Strata page is marked "unverified".

## Identity check

The runtime is Strata, repo https://github.com/Niko1221/Strata (MIT license, v0.2.46 in the README). Packs on Hugging Face live under https://huggingface.co/strata-engine. It ships SQ-10 / SQ-15 / SQ-20 packs (Inkling-2-Mini) and SQ-64 / SQ-96 / SQ-128 (Hy4-Flash, Ling 3.2 Air), and its Mac guide describes SSD expert streaming. The README lists Apple Silicon (M1 or newer) as supported hardware via https://github.com/Niko1221/Strata/blob/main/docs/MAC.md.

Primary sources used:
- README: https://github.com/Niko1221/Strata
- Mac guide: https://github.com/Niko1221/Strata/blob/main/docs/MAC.md
- Model catalog: https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md
- Inkling-2-Mini pack card: https://huggingface.co/strata-engine/Inkling-2-Mini-Strata
- Community benchmarks (no Mac rows): https://github.com/Niko1221/Strata/blob/main/docs/COMMUNITY_BENCHMARKS.md

## Important finding: the user-supplied Inkling-2-Mini 16 GB row is NOT in the primary sources

The row "Inkling-2-Mini, 16 GB Mac, SQ-10 ~18-25 decode / ~130-210 prefill; IQ3_S ~19-27.8 / ~145-210; SQ-15 or 4-bit ~6.5-9.5 / ~150" was not found on any Strata primary page. MODELS.md only maps SQ-10 to a "16 GB Mac", SQ-15 to a "24 GB Mac", SQ-20 to "32+ GB unified" (sizes only, no speeds). Treat that row as **unverified**. Secondary, non-Strata community pages seen in search (not fetched or checked, unverified): https://www.contextstudios.ai/local-ai/adrithk--inkling2-mini-lookatmyquant-8-9gb-serial-1x-mac-m5-air (about 20.9 tok/s on a 16 GB M5 Air, a different 8.9 GB quant) and a 24 GB M4 mini recipe (about 26.2 decode, 194 prefill, cold 4.7K prompt) at https://www.contextstudios.ai/local-ai/bertholomus--inkling-2-mini-exlr8-bit225-tessera-dflash2-1x-mac-mini-m4-24gb.

## Measured Mac numbers published by Strata

Only three machines have been measured by Strata: M5 Max 128 GB, M4 Mac mini 32 GB, M1 Max 34 GB (MAC.md). Decode figures with MTP / draft decoding are marked.

| Model (params) | Pack / quant | File size | Mac | Decode tok/s | Prefill tok/s | Context / notes | Source |
|---|---|---|---|---|---|---|---|
| Inkling-2-Mini (params unverified) | SQ-20 | 19.35 GB | M5 Max 128 GB | 108.9 (built-in draft decoding) | 3,063 | thinking off; 597.2 aggregate at 64 concurrent (pack attribution for the two aggregate numbers unclear) | https://huggingface.co/strata-engine/Inkling-2-Mini-Strata |
| Inkling-2-Mini | SQ-15 | 14.35 GB | M5 Max 128 GB | 100.0 | 3,023 | thinking off; 542.5 aggregate at 64 | same |
| Inkling-2-Mini | SQ-10 | 10.47 GB | M5 Max 128 GB | 114.5 | 2,997 | thinking off | same |
| Inkling-2-Mini | SQ-10 | 10.47 GB | M4 Mac mini 32 GB | 27.6 (code prompts; a 28.3 peak was excluded by the page) | 312.3 | thinking off; 73.1 aggregate at 32 concurrent; context length not stated | same |
| Qwen3.8-Flash-Next (about 125B per third-party blog, unverified; active params unverified) | Q2_0 | 37.6 GB | M5 Max 128 GB | 119.5 story-prompt-1 / 108.2 story (MTP `--spec 2` plus suffix drafter); 87.4 / 87.3 no MTP | about 1,430 (4K) / 1,460 (32K) | resident; 200-token greedy | https://github.com/Niko1221/Strata/blob/main/docs/MAC.md |
| Qwen3.8-Flash-Next | IQ3_XXS | 47.0 GB | M5 Max 128 GB | 108.9 / 97.0 (MTP + suffix); 78.7 / 78.6 no MTP | about 1,260 / 1,240 | resident | MAC.md |
| Qwen3.8-Flash-Next | IQ3_S | 54.8 GB | M5 Max 128 GB | 98.2 / 94.1 (MTP, suffix off); 74.5 / 74.3 no MTP | about 1,320 / 1,140-1,190 (first 4K prompt after start: 413) | resident | MAC.md |
| Qwen3.8-Flash-Next | UD-Q4_K_XL (Unsloth) | 82.6 GB | M5 Max 128 GB | 94.0 short / 73.7 story (MTP); 60.7 / 59.7 no MTP | about 1,150 / 1,290 | resident; llama.cpp Metal 48.4 / 47.3 | MAC.md |
| Qwen3.8-Flash-Next | UD-Q5_K_XL | 103.9 GB | M5 Max 128 GB | 28 no MTP; 41.8 `--spec 2`; 50.6 `--spec 3` | about 1,070 / 1,110 | streamed (exceeds 86.6 GB Metal buffer); arena about 65-67 GB | MAC.md |
| Qwen3.8-Flash-Next | UD-Q6_K_XL | 114.8 GB | M5 Max 128 GB | 47-51 (`--spec 3`) | about 1,020 / 1,020 | streamed | MAC.md |
| Qwen3.8-Flash-Next | Q2_0 | 37.6 GB | M4 Mac mini 32 GB | 14.1 short / 13.5 story / 13.1 after 6K doc | 93.6 (4K) | SSD expert streaming, no MTP, experts copy (40 GB side file), medians of 5 | MAC.md |
| Qwen3.8-Flash-Next | IQ3_XXS | 47.0 GB | M4 Mac mini 32 GB | 10.0 / 9.2 / 7.7 | 65.8 (4K) | SSD streaming; with experts copy after 6K doc 8.62 decode, 84.1 prefill (7.37 / 64.7 without) | MAC.md |
| Qwen3.8-Flash-Next | Q2_0, 64-slot expert cache | 37.6 GB | M1 Max 34 GB | 7.9 | 186 (9,940-token prompt) | streamed | MAC.md |
| Qwen3.8-Flash-Next | Gyro-S (agentionai) | 29.7 GB + 28.8 GB n-gram table | M4 Mac mini 32 GB | 9.14 story (120 tok) | 109 (4,065-token prompt) | streamed, no experts copy, one token per step, 18.6 GB held | MAC.md |
| Qwen3.8-Flash-Next | Gyro-M | 63.2 GB | none | not measured (no tested Mac could hold it) | not measured | | MAC.md |
| Qwen4-35B-A3B | Compact / Balanced / Ultra | 11.49 / 22.64 / 28.08 GB | "16 GiB Mac" tier only | no Mac numbers published (unverified) | none | Metal runs it; MTP supported, DFlash2 falls back to MTP | https://github.com/Niko1221/Strata (README) and https://github.com/Niko1221/Strata/blob/main/docs/QWEN4_35B.md |
| Muse-Glimmer 1.5 30B | GSQ-RCO IQ2_XS..IQ3_S (10.23-12.52 GiB) etc. | | none | no Mac numbers found (unverified) | | | README |
| Mistral 5 NemoChonk Nano (95B-A7B preview) | Compact 35.53 GiB / Ultra 47.22 GiB | | none | no Mac numbers found (unverified); NEMOCHONK.md has no Mac content | | | README, https://github.com/Niko1221/Strata/blob/main/docs/NEMOCHONK.md |
| Tencent Hy4-Flash | SQ-64 62.0 / SQ-96 89.6 / SQ-128 113.7 GB | | MODELS.md lists SQ-96 and SQ-128 for 128 GB unified | no Mac numbers found (unverified) | | | https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md |
| Ling 3.2 Air | SQ-96 80.88 GiB | | README lists "128 GiB unified memory" | no Mac numbers found (unverified) | | | README |
| DeepSeek-V4.1-Flash-1214 | GSQ-RCO IQ1_S..IQ2_XXS | | README says Apple Silicon capable from GGUF | no Mac numbers; DEEPSEEK_MAC.md says Strata dropped Mac support after v0.2.13 | | | https://github.com/Niko1221/Strata/blob/main/docs/DEEPSEEK_MAC.md |
| Qwen3.6-35B-A3B / Ornith-1.5-35B-A3B | UD / Q4_K_M.. | 21.7-37.8 GB | none | not supported on the Mac engine (Qwen3.6) | | | MODELS.md |

Other MAC.md facts for targets: M4 Mini 32 GB vs llama.cpp CPU on the same machine, Q2_0 decode 6.3 / IQ3_XXS 4.1 and 4K prefill 21.2 / 8.7. On M5 Max, llama.cpp Metal Q2_0 decode 56.6, prefill 887 / 809 (4K / 32K). Concurrent (`--parallel`, M5 Max, IQ3_S, MTP): 1 req 85 aggregate; 4 req 119-125 aggregate, 32-40 per request. Vision timing on M4 32 GB: 260-token image 0.45 s GPU. Context measured up to 32K; recommended 32K below 96 GB, 64K from 96 GB. macOS 26 is needed for fast prompt kernels (macOS 15 prompt speed about 10x slower).

## Techniques Strata credits (all from MAC.md unless noted)

Link for each: https://github.com/Niko1221/Strata/blob/main/docs/MAC.md
- SSD expert streaming with a resident arena (hot experts in memory, rest read on demand with read-ahead). Streams when weights plus 12 GiB overhead exceed Metal's share; arena is min(Metal share, available minus macOS reserve of 7 GB or 15%), filled in 1.5 GB steps. Arena size matters: 5.7-9.3 GB gave about 8.3 tok/s versus 13.5 at full size on the M4 32 GB Q2_0.
- Experts copy (`<model>.experts`): the three matrices of each expert stored contiguously so one read per expert; about 17% faster decode and 30% faster prompt on 32 GB M4; skipped on 96 GB+ Macs.
- Wired memory: on 64 GB+ the filled arena is `mlock`ed (`STRATA_METAL_WIRE_ARENA=0` disables); GPU keeps about 3/4 of unified memory resident (107.5 of 128 GB on M5 Max); largest Metal buffer 86.6 GB.
- Speculative decoding: MTP `--spec 2` default, `--spec 3 --spec-min-p 0.5` for IQ3_S / Q2_0 / Coder; suffix drafter; MTP skipped on streaming Macs under 96 GB (draft layer's 1.2 GB better used as expert cache). Inkling uses built-in draft decoding (W=4 Beam / DSpark) per the pack card https://huggingface.co/strata-engine/Inkling-2-Mini-Strata.
- Prompt chunking: `STRATA_METAL_PROMPT_CHUNK` 4096 for streaming Macs 96 GB+, 1024 below (default 2048 resident); prompt GEMM kernels need macOS 26.
- fp16 GEMVs `STRATA_METAL_F16=1` (M5 Max decode +9-15%), Q8_0 hyper-connection read, decode fusions, `STRATA_METAL_PROMPT_EXPERTS=v3` for M5.
- Vision on GPU (separate 0.64 GB add-on for Inkling; "Pictures always run on the Mac GPU" per MODELS.md); vision toggle via `--vision`.
- Prompt / conversation caching, "microbatch" flags: not documented on the Mac pages I read (unverified; the looped adapter notes "conversation cache off").

## GGUF availability (llama.cpp-style engines)

| Model | HF repo id | Closest quant | Verified |
|---|---|---|---|
| Inkling-2-Mini | `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` (needs llama.cpp b12611+; IQ3_S 11.43 GB, IQ3_XXS 10.61, Q2_K_XL 9.79, IQ2_S 8.98) | IQ3_S for SQ-10 / SQ-15 class; fetched repo page | yes |
| Inkling-2-Mini | `unsloth/Inkling-2-Mini-GGUF` (arch `inkling2_loop`; UD-Q4_K_XL 17.63 GB, UD-Q4_K_M 16.61, UD-IQ3_XXS 11.66, UD-Q8_K_XL 22.87) | UD-Q4_K_XL | yes (llama.cpp support implied, version not stated) |
| Qwen4-35B-A3B | `ISTA-DASLab` GSQ-RCO GGUF and Unsloth UD GGUF named in README; exact repo ids unverified | Q3_K_XL 20.1 GB / UD-Q4_K_XL | repo ids unverified |
| Muse-Glimmer 1.5 30B | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`, `unsloth/Muse-Glimmer-1.5-30B-GGUF`, `meta-models/Muse-Glimmer-1.5-30B-GGUF` (links from README; not opened) | UD-Q4_K_XL 14.61 GiB | unverified |
| Qwen3.8-Flash-Next | `agentionai/Qwen3.8-Flash-Next-Gyro-GGUF` (Gyro uses trellis quants, probably not loadable by stock llama.cpp, unverified); Unsloth / ISTA repos named in README without ids | Q2_0 / IQ3_XXS / UD-Q4_K_XL | repo ids unverified |
| DeepSeek-V4.1-Flash-1214 | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` | IQ1_S 96.71 GiB | unverified (not opened) |
| NemoChonk Nano, Hy4-Flash, Ling 3.2 Air | Strata packs only (`strata-engine/...`); no GGUF listed | n/a | unverified |

## Gaps

- No Strata-published Mac numbers for 16 GB or 24 GB Macs (the machines SQ-10 / SQ-15 target), nor for Qwen4-35B-A3B, Muse-Glimmer, NemoChonk, Hy4-Flash, Ling, or DeepSeek on Mac.
- Parameter counts and active-parameter counts for Inkling-2-Mini and Qwen3.8-Flash-Next were not on pages I read (the 125B figure comes from a third-party blog, https://modelfit.io/blog/strata-qwen38-flash-next-mac/): unverified.
- Strata's own Mac docs state results are new and only three machines were measured; community Mac reports are requested but none are in COMMUNITY_BENCHMARKS.md.
