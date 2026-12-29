#!/bin/sh
# Install TueriLLM on Linux or macOS, as the `tuerillm` and `tllm` commands.
#
#   curl -fsSL https://github.com/MicroHealthLLC/tuerillm/releases/latest/download/install.sh | sh
#
# Downloads the latest release's standalone binary for this OS and CPU, checks it
# against the release's SHA256SUMS.txt, then runs `tuerillm install`, which copies
# it to ~/.local/bin (/usr/local/bin as root), links `tllm`, and adds the folder
# to PATH in your shell rc files. Arguments are passed to `tuerillm install`:
#
#   sh install.sh --bin-dir /opt/bin --no-modify-path
#
# Environment: TUERILLM_VERSION=0.8.0 installs that release instead of the latest.
# Undo with `tuerillm uninstall`.
set -eu

REPO="MicroHealthLLC/tuerillm"
if [ -n "${TUERILLM_VERSION:-}" ]; then
  BASE="https://github.com/${REPO}/releases/download/v${TUERILLM_VERSION#v}"
else
  BASE="https://github.com/${REPO}/releases/latest/download"
fi

say() { printf '%s\n' "$*"; }
fail() { printf 'tuerillm install: %s\n' "$*" >&2; exit 1; }

case "$(uname -s)" in
  Linux)
    case "$(uname -m)" in
      x86_64 | amd64) ASSET="tuerillm-linux-x86_64" ;;
      aarch64 | arm64) ASSET="tuerillm-linux-aarch64" ;;
      *) fail "no TueriLLM build for Linux $(uname -m)." ;;
    esac
    ;;
  Darwin) ASSET="tuerillm-macos-universal" ;;
  *) fail "this installer is for Linux and macOS; on Windows run install.ps1." ;;
esac

fetch() {
  # fetch <url> <file>
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$2" "$1"
  else
    fail "needs curl or wget."
  fi
}

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

# A work folder under $HOME: /tmp is mounted noexec on many hardened hosts.
work=$(mktemp -d "${HOME}/.tuerillm-install.XXXXXX") || fail "cannot create a work folder in ${HOME}."
trap 'rm -rf "$work"' EXIT INT TERM

say "Downloading ${ASSET} from ${BASE} …"
fetch "${BASE}/${ASSET}" "${work}/tuerillm" || fail "download failed: ${BASE}/${ASSET}"
fetch "${BASE}/SHA256SUMS.txt" "${work}/SHA256SUMS.txt" || fail "download failed: ${BASE}/SHA256SUMS.txt"

want=$(awk -v n="${ASSET}" '$2 == n || $2 == "*" n { print $1 }' "${work}/SHA256SUMS.txt")
[ -n "${want}" ] || fail "${ASSET} is not listed in SHA256SUMS.txt."
got=$(sha256 "${work}/tuerillm")
[ "${got}" = "${want}" ] || fail "SHA-256 mismatch for ${ASSET} (expected ${want}, got ${got})."
say "SHA-256 verified."

chmod 0755 "${work}/tuerillm"
if [ "$(uname -s)" = Darwin ]; then
  xattr -d com.apple.quarantine "${work}/tuerillm" 2>/dev/null || true
fi
"${work}/tuerillm" install "$@"
