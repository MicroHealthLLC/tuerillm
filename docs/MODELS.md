# Models

| Family | GGUF `general.architecture` | Status | Kernel needs |
|---|---|---|---|
| NemoChonk (Nano, Flash) | `nemochonk` | Recognized, planned, tokenizer and template verified; kernels pending | gated delta product, DSA sparse attention (single KV head, FP8 indexer), 512-expert MoE with latent experts, MXFP4, hyper-connections, squared-ReLU, MTP |
| Muse Glimmer 1.5 | `muse-glimmer` | Recognized, planned, template verified; kernels pending | GQA (2 KV heads), 3:1 sliding (2048) / global, QK-norm, gated attention, softcap 20, dflash draft |
| Mistral Multimodal Embed | `mistral_contrastive` | Recognized, planned; kernels pending | 14-layer text tower, 24-layer vision tower, 1024-d projection |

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
