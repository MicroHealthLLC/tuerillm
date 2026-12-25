#!/usr/bin/env bash
# Ground-truth reference for Gemma 4 E2B, to validate TueriLLM's forward pass.
#
# Builds llama.cpp (CPU) and dumps a greedy continuation + the exact prompt token ids for a
# fixed prompt. TueriLLM must feed the SAME token ids and (a) greedy-decode the same
# continuation and (b) match the last-token logit vector within tolerance.
#
# Usage:  gemma_reference.sh /path/to/gemma-4-E2B-it-Q8_0.gguf  "The capital of France is"
set -euo pipefail

MODEL="${1:?usage: gemma_reference.sh <model.gguf> [prompt]}"
PROMPT="${2:-The capital of France is}"
LCPP="${LLAMA_CPP:-$HOME/tllm-gemma/llama.cpp}"

if [ ! -x "$LCPP/build/bin/llama-cli" ]; then
  # CPU-only build (no GPU contention, enough for a small-model reference)
  cmake -S "$LCPP" -B "$LCPP/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
  cmake --build "$LCPP/build" -j "$(nproc)" --target llama-cli
fi

# --verbose-prompt prints the tokenized prompt (ids); --temp 0 = greedy.
"$LCPP/build/bin/llama-cli" -m "$MODEL" --temp 0 -n 16 -c 512 -t "$(nproc)" \
  -st --simple-io --verbose-prompt -p "$PROMPT"
