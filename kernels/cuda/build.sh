#!/usr/bin/env bash
set -euo pipefail
# Compile TLLM-W4/W8 CUDA C++ kernels to PTX in seconds via local nvcc or fips-cuda-devel Docker.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUT_DIR="$REPO_ROOT/crates/tllm-cuda/ptx"
mkdir -p "$OUT_DIR"

ARCH="${TLLM_CUDA_ARCH:-sm_86}"
mkdir -p "$OUT_DIR"

compile_cu() {
  local name="$1"
  local src="/work/kernels/cuda/${name}.cu"
  local out="/work/crates/tllm-cuda/ptx/${name}.${ARCH}.ptx"
  if command -v nvcc >/dev/null 2>&1; then
    nvcc -O3 -arch="$ARCH" --ptx --use_fast_math \
      -I"$REPO_ROOT/kernels/common" \
      "$SCRIPT_DIR/${name}.cu" \
      -o "$OUT_DIR/${name}.${ARCH}.ptx"
  else
    IMAGE="${TLLM_CUDA_DOCKER_IMAGE:-bedc6bef1083}"
    docker run --rm -u "$(id -u):$(id -g)" -v "$REPO_ROOT:/work" -w /work "$IMAGE" \
      /usr/local/cuda/bin/nvcc -O3 -arch="$ARCH" --ptx --use_fast_math \
        -I/work/kernels/common \
        "$src" -o "$out"
  fi
  ls -lh "$OUT_DIR/${name}.${ARCH}.ptx"
}

compile_cu tllm_w4_marlin
compile_cu tllm_w4_repack
compile_cu tllm_w4_moe
compile_cu tllm_w8
compile_cu tllm_compact_q4k
compile_cu tllm_int8_marlin
compile_cu tllm_int8_moe
compile_cu tllm_iq2xxs_moe
