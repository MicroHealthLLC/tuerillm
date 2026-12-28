#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/package-macos.sh --binary <path> --version <ver> [--arch <arch>] --out <dir>

Builds and verifies TueriLLM macOS release artifacts:
  - tuerillm-macos-<arch>
  - tuerillm-<ver>-macos-<arch>.tar.gz
  - SHA256SUMS.txt

Options:
  --binary <path>   Path to compiled tuerillm release binary (required)
  --version <ver>   Release version, e.g. 0.1.0 or v0.1.0 (required)
  --arch <arch>     Target architecture: arm64 (or aarch64) or x86_64 (default: arm64)
  --out <dir>       Output directory for built artifacts (required)
  -h, --help        Show this help message
EOF
}

BINARY=""
VERSION=""
ARCH="arm64"
OUT_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --binary)
            BINARY="${2:-}"
            shift 2
            ;;
        --version)
            VERSION="${2:-}"
            shift 2
            ;;
        --arch)
            ARCH="${2:-}"
            shift 2
            ;;
        --out)
            OUT_DIR="${2:-}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${BINARY}" || -z "${VERSION}" || -z "${OUT_DIR}" ]]; then
    echo "error: --binary, --version, and --out are required" >&2
    usage >&2
    exit 2
fi

# Strip optional leading "v" from version tags (e.g. v0.1.0 -> 0.1.0).
VERSION="${VERSION#v}"
if [[ -z "${VERSION}" ]]; then
    echo "error: --version must not be empty" >&2
    exit 2
fi

case "${ARCH}" in
    arm64|aarch64)
        ARCH="arm64"
        ;;
    x86_64)
        ARCH="x86_64"
        ;;
    *)
        echo "error: unsupported --arch '${ARCH}' (expected arm64, aarch64, or x86_64)" >&2
        exit 2
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ ! -f "${BINARY}" ]]; then
    echo "error: binary not found: ${BINARY}" >&2
    exit 1
fi
if [[ ! -x "${BINARY}" ]]; then
    echo "error: binary is not executable: ${BINARY}" >&2
    exit 1
fi
BINARY="$(cd "$(dirname "${BINARY}")" && pwd)/$(basename "${BINARY}")"

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

RAW_BIN_NAME="tuerillm-macos-${ARCH}"
TARBALL_NAME="tuerillm-${VERSION}-macos-${ARCH}.tar.gz"
RAW_BIN_PATH="${OUT_DIR}/${RAW_BIN_NAME}"
TARBALL_PATH="${OUT_DIR}/${TARBALL_NAME}"
CHECKSUMS_PATH="${OUT_DIR}/SHA256SUMS.txt"

TAR_ROOT="tuerillm-${VERSION}-macos-${ARCH}"
TAR_STAGE="${WORK_DIR}/${TAR_ROOT}"
mkdir -p "${TAR_STAGE}/completions"

echo "==> Staging TueriLLM ${VERSION} (macos-${ARCH})"
install -m 0755 "${BINARY}" "${TAR_STAGE}/tuerillm"
install -m 0644 "${REPO_ROOT}/LICENSE" "${TAR_STAGE}/LICENSE"
install -m 0644 "${REPO_ROOT}/README.md" "${TAR_STAGE}/README.md"
install -m 0644 "${REPO_ROOT}/tuerillm.example.toml" "${TAR_STAGE}/tuerillm.example.toml"

# Generate shell completions via `tuerillm completions <shell>`.
echo "==> Generating shell completions"
"${BINARY}" completions bash > "${TAR_STAGE}/completions/tuerillm.bash"
"${BINARY}" completions zsh  > "${TAR_STAGE}/completions/_tuerillm"
"${BINARY}" completions fish > "${TAR_STAGE}/completions/tuerillm.fish"
for comp_file in \
    "${TAR_STAGE}/completions/tuerillm.bash" \
    "${TAR_STAGE}/completions/_tuerillm" \
    "${TAR_STAGE}/completions/tuerillm.fish"; do
    if [[ ! -s "${comp_file}" ]]; then
        echo "error: generated completion file is empty: ${comp_file}" >&2
        exit 1
    fi
    chmod 0644 "${comp_file}"
done

# 1. Standalone raw binary
echo "==> Copying standalone binary: ${RAW_BIN_NAME}"
install -m 0755 "${TAR_STAGE}/tuerillm" "${RAW_BIN_PATH}"

# 2. Tarball (COPYFILE_DISABLE=1 prevents AppleDouble ._* metadata entries on macOS BSD tar)
echo "==> Building tarball: ${TARBALL_NAME}"
COPYFILE_DISABLE=1 tar -czf "${TARBALL_PATH}" -C "${WORK_DIR}" "${TAR_ROOT}"

# 3. Checksums
echo "==> Generating SHA256SUMS.txt"
sha256_gen() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$@"
    elif command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$@"
    else
        echo "error: neither shasum nor sha256sum found" >&2
        exit 1
    fi
}

sha256_check() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 -c "$@"
    elif command -v sha256sum >/dev/null 2>&1; then
        sha256sum -c "$@"
    else
        echo "error: neither shasum nor sha256sum found" >&2
        exit 1
    fi
}

(
    cd "${OUT_DIR}"
    LC_ALL=C sha256_gen \
        "${RAW_BIN_NAME}" \
        "${TARBALL_NAME}" \
        | LC_ALL=C sort -k2 > "${CHECKSUMS_PATH}"
)

# 4. Verify every artifact
echo "==> Verifying artifacts"

echo "--- Standalone binary --version ---"
GOT_VER="$("${RAW_BIN_PATH}" --version)"
echo "${GOT_VER}"
if ! grep -Fq "${VERSION}" <<< "${GOT_VER}"; then
    echo "error: binary version '${GOT_VER}' does not contain expected '${VERSION}'" >&2
    exit 1
fi

echo "--- Tarball contents ---"
tar -tzf "${TARBALL_PATH}"

echo "--- SHA256SUMS.txt verification ---"
(
    cd "${OUT_DIR}"
    sha256_check SHA256SUMS.txt
)

echo "==> All macOS artifacts built and verified in ${OUT_DIR}"
ls -lh "${OUT_DIR}"
