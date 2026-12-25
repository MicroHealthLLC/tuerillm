#!/usr/bin/env bash
# Compile the Rust kernels to PTX and stage the artifact the host crate embeds.
#
# Requires (see docs/ROADMAP.md milestone 1):
#   rustup toolchain install nightly
#   rustup component add rust-src llvm-bitcode-linker llvm-tools
#   rustup target add nvptx64-nvidia-cuda
#
# The committed PTX targets a virtual arch (sm_75 by default); the CUDA driver JITs it
# up to the exact GPU at load time, so one artifact covers Turing through Blackwell for
# these tensor-core-free ops. GEMM/attention will add per-arch PTX later.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
arch="${TLLM_PTX_ARCH:-sm_75}"
out_dir="$here/ptx"
mkdir -p "$out_dir"

echo "building tllm-kernels -> PTX ($arch)"
RUSTFLAGS="-C target-cpu=$arch" cargo +nightly build \
    --release \
    --manifest-path "$here/Cargo.toml" \
    --target nvptx64-nvidia-cuda \
    -Z build-std=core

src="$here/../../target/nvptx64-nvidia-cuda/release/tllm_kernels.ptx"
dst="$out_dir/kernels.$arch.ptx"
cp "$src" "$dst"
echo "wrote $dst ($(wc -l < "$dst") lines)"
echo "entry points:"
grep -oE '\.entry [a-zA-Z0-9_]+' "$dst" | sed 's/^/  /'
