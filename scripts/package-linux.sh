#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/package-linux.sh --binary <path> --version <ver> --arch <arch> --out <dir>

Builds and verifies TueriLLM Linux release artifacts:
  - tuerillm-linux-<arch>
  - tuerillm-<ver>-linux-<arch>.tar.gz
  - tuerillm_<ver>_<deb-arch>.deb
  - tuerillm-<ver>-1.<rpm-arch>.rpm
  - TueriLLM-<ver>-<arch>.AppImage
  - SHA256SUMS.txt

Options:
  --binary <path>   Path to compiled tuerillm release binary (required)
  --version <ver>   Release version, e.g. 0.1.0 or v0.1.0 (required)
  --arch <arch>     Target architecture: x86_64 or aarch64 (default: x86_64)
  --out <dir>       Output directory for built artifacts (required)
  -h, --help        Show this help message

Environment overrides:
  NFPM              Path to nfpm binary (default: nfpm on PATH)
  APPIMAGETOOL      Path to appimagetool binary/AppImage (default: appimagetool on PATH)
  SKIP_APPIMAGE     Set to 1 to skip building and verifying the AppImage artifact
EOF
}

BINARY=""
VERSION=""
ARCH="x86_64"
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
    x86_64)
        NFPM_ARCH="amd64"
        DEB_ARCH="amd64"
        RPM_ARCH="x86_64"
        APPIMAGE_ARCH="x86_64"
        ;;
    aarch64)
        NFPM_ARCH="arm64"
        DEB_ARCH="arm64"
        RPM_ARCH="aarch64"
        APPIMAGE_ARCH="aarch64"
        ;;
    *)
        echo "error: unsupported --arch '${ARCH}' (expected x86_64 or aarch64)" >&2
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

NFPM_BIN="${NFPM:-$(command -v nfpm || true)}"
APPIMAGETOOL_BIN="${APPIMAGETOOL:-$(command -v appimagetool || true)}"
SKIP_APPIMAGE="${SKIP_APPIMAGE:-0}"

if [[ -z "${NFPM_BIN}" || ! -x "${NFPM_BIN}" ]]; then
    echo "error: nfpm not found (install nfpm or set NFPM=/path/to/nfpm)" >&2
    exit 1
fi
if [[ "${SKIP_APPIMAGE}" != "1" ]] && [[ -z "${APPIMAGETOOL_BIN}" || ! -x "${APPIMAGETOOL_BIN}" ]]; then
    echo "error: appimagetool not found (install appimagetool, set APPIMAGETOOL=/path/to/appimagetool, or set SKIP_APPIMAGE=1)" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

STAGING_DIR="${WORK_DIR}/staging"
mkdir -p \
    "${STAGING_DIR}/bin" \
    "${STAGING_DIR}/systemd" \
    "${STAGING_DIR}/etc" \
    "${STAGING_DIR}/doc" \
    "${STAGING_DIR}/completions"

echo "==> Staging TueriLLM ${VERSION} (${ARCH})"
install -m 0755 "${BINARY}" "${STAGING_DIR}/bin/tuerillm"
install -m 0644 "${REPO_ROOT}/LICENSE" "${STAGING_DIR}/doc/LICENSE"
install -m 0644 "${REPO_ROOT}/README.md" "${STAGING_DIR}/doc/README.md"
install -m 0644 "${REPO_ROOT}/tuerillm.example.toml" "${STAGING_DIR}/etc/config.toml"

# Generate packaged systemd unit from deploy/systemd/tuerillm.service with /usr/bin/tuerillm.
sed 's|^ExecStart=/usr/local/bin/tuerillm serve$|ExecStart=/usr/bin/tuerillm serve|' \
    "${REPO_ROOT}/deploy/systemd/tuerillm.service" > "${STAGING_DIR}/systemd/tuerillm.service"
if ! grep -q '^ExecStart=/usr/bin/tuerillm serve$' "${STAGING_DIR}/systemd/tuerillm.service"; then
    echo "error: failed to rewrite ExecStart in packaged systemd unit" >&2
    exit 1
fi
chmod 0644 "${STAGING_DIR}/systemd/tuerillm.service"

# Generate shell completions via `tuerillm completions <shell>`.
echo "==> Generating shell completions"
"${BINARY}" completions bash > "${STAGING_DIR}/completions/tuerillm.bash"
"${BINARY}" completions zsh  > "${STAGING_DIR}/completions/_tuerillm"
"${BINARY}" completions fish > "${STAGING_DIR}/completions/tuerillm.fish"
for comp_file in \
    "${STAGING_DIR}/completions/tuerillm.bash" \
    "${STAGING_DIR}/completions/_tuerillm" \
    "${STAGING_DIR}/completions/tuerillm.fish"; do
    if [[ ! -s "${comp_file}" ]]; then
        echo "error: generated completion file is empty: ${comp_file}" >&2
        exit 1
    fi
    chmod 0644 "${comp_file}"
done

# Artifact names and paths
RAW_BIN_NAME="tuerillm-linux-${ARCH}"
TARBALL_NAME="tuerillm-${VERSION}-linux-${ARCH}.tar.gz"
DEB_NAME="tuerillm_${VERSION}_${DEB_ARCH}.deb"
RPM_NAME="tuerillm-${VERSION}-1.${RPM_ARCH}.rpm"
APPIMAGE_NAME="TueriLLM-${VERSION}-${APPIMAGE_ARCH}.AppImage"

RAW_BIN_PATH="${OUT_DIR}/${RAW_BIN_NAME}"
TARBALL_PATH="${OUT_DIR}/${TARBALL_NAME}"
DEB_PATH="${OUT_DIR}/${DEB_NAME}"
RPM_PATH="${OUT_DIR}/${RPM_NAME}"
APPIMAGE_PATH="${OUT_DIR}/${APPIMAGE_NAME}"
CHECKSUMS_PATH="${OUT_DIR}/SHA256SUMS.txt"

# 1. Standalone raw binary
echo "==> Copying standalone binary: ${RAW_BIN_NAME}"
install -m 0755 "${STAGING_DIR}/bin/tuerillm" "${RAW_BIN_PATH}"

# 2. Tarball
echo "==> Building tarball: ${TARBALL_NAME}"
TAR_ROOT="tuerillm-${VERSION}-linux-${ARCH}"
TAR_STAGE="${WORK_DIR}/${TAR_ROOT}"
mkdir -p "${TAR_STAGE}/deploy/systemd" "${TAR_STAGE}/completions"
install -m 0755 "${STAGING_DIR}/bin/tuerillm" "${TAR_STAGE}/tuerillm"
install -m 0644 "${REPO_ROOT}/LICENSE" "${TAR_STAGE}/LICENSE"
install -m 0644 "${REPO_ROOT}/README.md" "${TAR_STAGE}/README.md"
install -m 0644 "${REPO_ROOT}/tuerillm.example.toml" "${TAR_STAGE}/tuerillm.example.toml"
install -m 0644 "${REPO_ROOT}/deploy/systemd/tuerillm.service" "${TAR_STAGE}/deploy/systemd/tuerillm.service"
install -m 0644 "${STAGING_DIR}/completions/tuerillm.bash" "${TAR_STAGE}/completions/tuerillm.bash"
install -m 0644 "${STAGING_DIR}/completions/_tuerillm" "${TAR_STAGE}/completions/_tuerillm"
install -m 0644 "${STAGING_DIR}/completions/tuerillm.fish" "${TAR_STAGE}/completions/tuerillm.fish"
tar --owner=0 --group=0 --numeric-owner -czf "${TARBALL_PATH}" -C "${WORK_DIR}" "${TAR_ROOT}"

# 3. Debian (.deb) and 4. RPM (.rpm) via nFPM
NFPM_CONFIG="${WORK_DIR}/nfpm.yaml"
sed \
    -e "s|\${VERSION}|${VERSION}|g" \
    -e "s|\${NFPM_ARCH}|${NFPM_ARCH}|g" \
    -e "s|\${STAGING_DIR}|${STAGING_DIR}|g" \
    "${REPO_ROOT}/packaging/nfpm.yaml" > "${NFPM_CONFIG}"

echo "==> Building Debian package: ${DEB_NAME}"
(
    cd "${REPO_ROOT}"
    "${NFPM_BIN}" package \
        --config "${NFPM_CONFIG}" \
        --packager deb \
        --target "${DEB_PATH}"
)

echo "==> Building RPM package: ${RPM_NAME}"
(
    cd "${REPO_ROOT}"
    "${NFPM_BIN}" package \
        --config "${NFPM_CONFIG}" \
        --packager rpm \
        --target "${RPM_PATH}"
)

# 5. AppImage
if [[ "${SKIP_APPIMAGE}" == "1" ]]; then
    echo "==> Skipping AppImage (SKIP_APPIMAGE=1)"
else
    echo "==> Building AppImage: ${APPIMAGE_NAME}"
    APPDIR="${WORK_DIR}/TueriLLM.AppDir"
    mkdir -p \
        "${APPDIR}/usr/bin" \
        "${APPDIR}/usr/share/applications" \
        "${APPDIR}/usr/share/icons/hicolor/scalable/apps" \
        "${APPDIR}/usr/share/doc/tuerillm"

    install -m 0755 "${STAGING_DIR}/bin/tuerillm" "${APPDIR}/usr/bin/tuerillm"
    install -m 0644 "${REPO_ROOT}/packaging/tuerillm.desktop" "${APPDIR}/tuerillm.desktop"
    install -m 0644 "${REPO_ROOT}/packaging/tuerillm.desktop" "${APPDIR}/usr/share/applications/tuerillm.desktop"
    install -m 0644 "${REPO_ROOT}/packaging/tuerillm.svg" "${APPDIR}/tuerillm.svg"
    install -m 0644 "${REPO_ROOT}/packaging/tuerillm.svg" "${APPDIR}/usr/share/icons/hicolor/scalable/apps/tuerillm.svg"
    ln -sf "tuerillm.svg" "${APPDIR}/.DirIcon"
    install -m 0644 "${REPO_ROOT}/LICENSE" "${APPDIR}/usr/share/doc/tuerillm/LICENSE"
    install -m 0644 "${REPO_ROOT}/README.md" "${APPDIR}/usr/share/doc/tuerillm/README.md"
    install -m 0644 "${REPO_ROOT}/tuerillm.example.toml" "${APPDIR}/usr/share/doc/tuerillm/tuerillm.example.toml"

    cat > "${APPDIR}/AppRun" <<'EOF'
#!/bin/sh
set -eu
HERE="$(dirname "$(readlink -f "$0")")"
exec "${HERE}/usr/bin/tuerillm" "$@"
EOF
    chmod 0755 "${APPDIR}/AppRun"

    ARCH="${APPIMAGE_ARCH}" APPIMAGE_EXTRACT_AND_RUN=1 \
        "${APPIMAGETOOL_BIN}" --no-appstream "${APPDIR}" "${APPIMAGE_PATH}"
    chmod 0755 "${APPIMAGE_PATH}"
fi

# 6. Checksums
echo "==> Generating SHA256SUMS.txt"
SUM_TARGETS=(
    "${RPM_NAME}"
    "${TARBALL_NAME}"
    "${RAW_BIN_NAME}"
    "${DEB_NAME}"
)
if [[ "${SKIP_APPIMAGE}" != "1" ]]; then
    SUM_TARGETS=("${APPIMAGE_NAME}" "${SUM_TARGETS[@]}")
fi
(
    cd "${OUT_DIR}"
    LC_ALL=C sha256sum "${SUM_TARGETS[@]}" | LC_ALL=C sort -k2 > "${CHECKSUMS_PATH}"
)

# 7. Verify every artifact
echo "==> Verifying artifacts"

echo "--- Standalone binary --version ---"
"${RAW_BIN_PATH}" --version

echo "--- Tarball contents ---"
tar -tzf "${TARBALL_PATH}"

echo "--- Debian package metadata & contents ---"
if command -v dpkg-deb >/dev/null 2>&1; then
    dpkg-deb -I "${DEB_PATH}"
    dpkg-deb -c "${DEB_PATH}"
else
    echo "error: dpkg-deb not found; cannot verify ${DEB_NAME}" >&2
    exit 1
fi

echo "--- RPM package metadata & contents ---"
if command -v rpm >/dev/null 2>&1; then
    rpm -qip "${RPM_PATH}"
    rpm -qlp "${RPM_PATH}"
else
    echo "error: rpm not found; cannot verify ${RPM_NAME}" >&2
    exit 1
fi

if [[ "${SKIP_APPIMAGE}" != "1" ]]; then
    echo "--- AppImage --appimage-extract-and-run --version ---"
    "${APPIMAGE_PATH}" --appimage-extract-and-run --version
fi

echo "--- SHA256SUMS.txt verification ---"
(
    cd "${OUT_DIR}"
    sha256sum -c SHA256SUMS.txt
)

echo "==> All artifacts built and verified in ${OUT_DIR}"
ls -lh "${OUT_DIR}"
