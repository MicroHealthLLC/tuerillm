# Models

| Family | GGUF `general.architecture` | Status | Kernel & Backend Path |
|---|---|---|---|
| Universal Open-Weight LLMs | `llama`, `mistral`, `mixtral`, `qwen2`, `qwen3`, `qwen2moe`, `qwen3moe`, `phi2`, `phi3`, `phi4`, `gemma`, `gemma2`, `gemma3`, `command-r`, `cohere2`, `starcoder2` | Ready | `UniversalBackend` (`PagedKvPool` `F16`/`BF16`/`FP8`, all 20 GGUF bit sizes, `ExpertBank` tiered MoE) |
| DeepSeek-V2 / V3 / R1 | `deepseek`, `deepseek2` | Ready | `UniversalBackend` (`QkvProj::Mla` Multi-Head Latent Attention + sigmoid/bias MoE + shared experts) |
| Gemma 4 (Text + Vision) | `gemma4` + `clip` (`gemma4v`) | Ready | `GemmaBackend` (PLE + dual head dims + CUDA-graph decode) + `VisionTower` `mmproj` splice |
| Muse Glimmer 1.5 + DFlash | `muse-glimmer` + `dflash` | Ready | `MuseGlimmerBackend` & `MuseGlimmerTpBackend` + `DflashDraft` EAGLE-3 low-rank tree selector |
| NemoChonk (Nano, Flash) | `nemochonk` | Ready | `NemoChonkBackend` (Gated-DeltaNet + `FP8` DSA sparse attention + `MXFP4` MoE + `MTP` + Strata tiering) |
| Embeddings (GGUF & Safetensors) | `bert`, `nomic-bert`, `jina-bert-v2`, `bge`, `mistral_contrastive` | Ready | `UniversalBackend` (CLS/Mean/EOS + L2 norm) & `EmbedBackend` |

## Quantization policy

Quality comes first. By default TueriLLM serves only formats at or above about 4.5 bits per weight: F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q5_0/1. MXFP4 is also served, because NemoChonk was trained with MXFP4 experts. IQ1/IQ2/IQ3, Q2_K and Q3_K need `engine.allow_low_bit = true`.

Recommended variants:

- Glimmer: `Q8_0`. Use BF16 if VRAM allows.
- NemoChonk Nano: `UD-Q8_K_XL` (MXFP4 experts with BF16 attention and dense layers).
- NemoChonk Flash: `MXFP4` from ggml-org.

## Bring-up checklist for a new model family

1. Spec parsing from GGUF metadata (`tllm_core::arch`) and a unit test with a synthetic header
2. Tokenizer golden test: 200 strings matched against reference ids from llama.cpp
3. Chat template render test against the real template, including tool calls and tool results
4. Tool-call parser test with the model's real output format
5. Kernel golden tests against the CPU references
6. End-to-end: perplexity within 0.5% of llama.cpp, plus greedy-output agreement over 256 tokens on 50 prompts
