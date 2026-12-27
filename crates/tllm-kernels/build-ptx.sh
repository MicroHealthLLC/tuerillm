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
# the tensor-core-free ops. A second sm_80 artifact additionally carries the bf16
# tensor-core (`mma.sync`) GEMM, which Turing cannot run; the host loads it on Ampere+.
#
#   TLLM_PTX_ARCH=sm_75   -> kernels.sm_75.ptx  (default; universal, no mma)
#   TLLM_PTX_ARCH=sm_80   -> kernels.sm_80.ptx  (adds gemm_bf16_f32_mma)
#   TLLM_PTX_ALL=1        -> build both in one go
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
out_dir="$here/ptx"
mkdir -p "$out_dir"

# entry=threads,min_ctas_per_sm
LAUNCH_BOUNDS="gemm_w8a8_tiled_128x128=512,1 gemm_w8a8_tiled_128x64=512,1 gemm_w8a8_tiled_128x32=512,1 moe_w8a8_tiled_128x32=512,1"

build_one() {
    local arch="$1"
    # The bf16 tensor-core GEMM (mma.sync) is legal only on sm_80+, so it is behind the
    # `mma` cargo feature and compiled into the sm_80 artifact alone.
    local features=()
    [[ "$arch" == "sm_80" ]] && features=(--features mma)
    echo "building tllm-kernels -> PTX ($arch) ${features[*]}"
    # `target-cpu` changes codegen per arch, so each arch is a distinct build; clean the
    # single output path between them so we never copy a stale artifact.
    rm -f "$here/../../target/nvptx64-nvidia-cuda/release/tllm_kernels.ptx"
    RUSTFLAGS="-C target-cpu=$arch" cargo +nightly build \
        --release \
        --manifest-path "$here/Cargo.toml" \
        --target nvptx64-nvidia-cuda \
        -Z build-std=core \
        "${features[@]}"
    local src="$here/../../target/nvptx64-nvidia-cuda/release/tllm_kernels.ptx"
    local dst="$out_dir/kernels.$arch.ptx"
    # Rust has no attribute for PTX launch bounds, so patch `.maxntid` / `.minnctapersm` into
    # the entries that need ptxas to cap registers (e.g. 512-thread CTAs → <= 128 regs/thread).
    awk -v bounds="$LAUNCH_BOUNDS" '
        BEGIN { n = split(bounds, a, " "); for (i = 1; i <= n; i++) { split(a[i], kv, "="); lb[kv[1]] = kv[2] } }
        /^\.visible \.entry / { name = $3; sub(/\(.*/, "", name); pending = (name in lb) ? name : "" }
        { print }
        pending != "" && /^\)/ { split(lb[pending], v, ","); print ".maxntid " v[1] ", 1, 1"; print ".minnctapersm " v[2]; pending = "" }
    ' "$src" > "$dst"
    echo "wrote $dst ($(wc -l < "$dst") lines)"
    echo "entry points:"
    grep -oE '\.entry [a-zA-Z0-9_]+' "$dst" | sed 's/^/  /'
}

if [[ "${TLLM_PTX_ALL:-0}" == "1" ]]; then
    build_one sm_75
    build_one sm_80
else
    build_one "${TLLM_PTX_ARCH:-sm_75}"
fi
