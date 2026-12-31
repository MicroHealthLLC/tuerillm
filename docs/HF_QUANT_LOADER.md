# HF quantized checkpoint loader

`tllm-core::hfquant` parses `quantization_config` from an HF `config.json` and repacks each
linear on the host into a GGUF block type that existing CUDA kernels run in-register.
`tllm-core::hf_gguf` presents an HF dir as an in-memory `Gguf` (llama, mistral, qwen2,
qwen3, qwen3_moe), so `UniversalBackend::load_hf` reuses the GGUF loaders unchanged.
`nemotron_h` (and dory2) and `inkling` call `HfQuant::load_linear` directly.

| HF format | Repack target | Load error vs reference |
|---|---|---|
| FP8 E4M3 (tensor, channel, block-128; compressed-tensors float-quantized) | Q8_0 | rms 5e-3 of the fp8 dequant |
| INT8 W8A8 (compressed-tensors int-quantized) | Q8_0, int8 kept verbatim | exact to the f16 scale |
| GPTQ / AWQ / compressed-tensors int4 sym | Q4_0 | <= 1e-3 of rms(w) |
| same, asym (zero point) | Q4_1 (d=s, m=-z*s) | <= 1e-3 |
| GPTQ act-order (g_idx) | dequant in K order, then Q8_0 | 4.8e-3 |
| NVFP4 (modelopt, compressed-tensors) | GGUF NVFP4 + tensor `out_scale` | bit-exact |
| MXFP4 | GGUF MXFP4 | bit-exact |

Notes:
- FP8 runs through the Q8_0 W8A8 tensor-core path. Native FP8 mma was not added because
  Q8_0 already has the fast GEMV and int8 prefill paths.
- Q4_0/Q4_1/NVFP4 use a dp4a multi-row GEMV (m <= 16) and a dequant-to-bf16 plus pipelined
  GEMM (m >= 17).
- `QuantWeight.out_scale` is applied after the matmul. Backends that cannot apply it use
  `HostWeight::without_out_scale()`.
- Tests: `cargo test -p tllm-core hfquant`, and the GPU parity test
  `hf_quant_gpu_tests` (skips without a driver). Example: `cargo run --release -p tllm-cuda
  --example hf_run -- <hf dir>`.
- Not done: Marlin port, native FP8 mma, bailing_moe (Ling) architecture.
