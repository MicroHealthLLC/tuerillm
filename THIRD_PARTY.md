# Third-party credits

TueriLLM is Apache-2.0-licensed. It builds on ideas and published techniques from these projects. No source files were copied unless a file says so in its header; any future port of code keeps the original copyright notice next to it, as their licenses require.

| Project | License | What TueriLLM borrows |
|---|---|---|
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs) (Eric Buehler) | MIT | Server and engine shape: paged-attention block manager, continuous-batching scheduler, OpenAI-compatible surface, tool-calling and MCP integration patterns |
| [candle](https://github.com/huggingface/candle) (Hugging Face) | MIT / Apache-2.0 | GGUF quantized block layouts and dequantization reference, Rust-on-CUDA device-management approach |
| [Strata](https://github.com/Niko1221/Strata) | MIT | Tiered MoE expert placement (hot experts in VRAM, cold in pinned host RAM), predictive expert prefetch, chunked prefill, Q4_K MoE kernel layout |
| [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer) | MIT | Desktop consumer-RAM/VRAM sizing presets, decayed-count expert tracking, and curated low-RAM entry-tier MoE catalog |
| [tandem.cpp](https://github.com/ewhacc/tandem.cpp) | MIT | Hybrid CPU/GPU MoE miss-computation, multi-token decoded-once AVX2 `Q8_K` IQ/K-quant CPU dot kernels, 2 MiB-aligned `mmap` pinning, and dynamic eviction hysteresis |
| [basalt](https://github.com/jesdga95/basalt) | MIT | Double-buffered non-evicting VRAM fetch scratch arenas, closed-loop `cudaEventQuery` `bus_share` CPU/PCIe overlap tuning, fused Gemma 4 / Qwen4 Hyper-Connections glue, and AVX2 IQ1/IQ2/K-quant kernels |
| [magnitude](https://github.com/magnitudedev/magnitude) | Apache-2.0 | Native Rust Apple Silicon Metal `ConcurrentEncoder` and indirect grouped MoE dispatch patterns |
| [Colibri](https://github.com/JustVugg/colibri) (Vincenzo Fornaro) | Apache-2.0 | Hierarchical VRAM → RAM → NVMe/SSD expert streaming model (dense layers resident, cold routed experts streamed from disk), direct GGUF catalog sizing, and curated frontier MoE model list |
| [Unsloth](https://github.com/unslothai/unsloth) | Apache-2.0 | Dynamic quantization (UD-*) variant handling, chat-template fixes, MTP/draft packaging conventions in their GGUF repos |
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | MIT | GGUF file format, ggml type ids and block layouts, `mmvq` / Metal `mul_mv` kernel techniques, pre-tokenizer regex conventions |
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | Automatic prefix caching design, one-shot custom all-reduce for PCIe GPUs, Mamba-2 `f16` SSM state cache |
| [SGLang](https://github.com/sgl-project/sglang) | Apache-2.0 | Overlap scheduler and speculative decoding design |
| [Marlin](https://github.com/IST-DASLab/marlin) | Apache-2.0 | In-register dequantization GEMM design for weight-only formats |

## Rust dependencies

All are permissively licensed (MIT and/or Apache-2.0). Notable ones: tokio, axum, reqwest + rustls (`ring` for crypto), clap, dialoguer, minijinja, fancy-regex, memmap2, half, cudarc (CUDA driver bindings, dynamically loaded), and boa_engine (JavaScript sandbox).

## Model licenses

Model weights are not part of this repository and keep their own licenses:

- NemoChonk Nano / Flash: Mistral 5 ecosystem open-weight license
- Muse Glimmer 1.5: see the model card's LICENSE and USAGE_POLICY
- Mistral Multimodal Embed 1B: see the model card
- Colibri-curated models (GLM-5.2/5.3/5.3-Flash, Kimi-K3/K3.1-Pro, MiMo-V2.6 Flash/Pro, Qwen3-Coder, Mistral Large 4, DeepSeek-V4.1-Flash): retain each upstream model card's license
