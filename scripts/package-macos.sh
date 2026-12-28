#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/package-macos.sh --binary <path> --version <ver> [--arch <arch>] --out <dir>

Builds and verifies TueriLLM macOS release artifacts (<arch> is "universal" for a
lipo'd arm64+x86_64 binary):
  - tuerillm-macos-<arch>                      standalone binary
  - tuerillm-<ver>-macos-<arch>.tar.gz         binary + completions + docs
  - TueriLLM-<ver>-macos-<arch>.pkg            installer (/usr/local/bin/tuerillm + /Applications/TueriLLM.app)
  - TueriLLM-<ver>-macos-<arch>.dmg            disk image: installer pkg + TueriLLM.app + README
  - SHA256SUMS.txt

Options:
  --binary <path>   Path to compiled tuerillm release binary, thin or universal (required)
  --version <ver>   Release version, e.g. 0.1.0 or v0.1.0 (required)
  --arch <arch>     universal, arm64 (aarch64) or x86_64 (default: detected with lipo)
  --out <dir>       Output directory for built artifacts (required)
  -h, --help        Show this help message

Signing / notarization (all optional; without them everything is ad-hoc signed):
  MACOS_SIGN_APP_IDENTITY        "Developer ID Application: ..." identity (default: "-" = ad-hoc)
  MACOS_SIGN_INSTALLER_IDENTITY  "Developer ID Installer: ..." identity for productsign (default: unsigned pkg)
  MACOS_SIGN_KEYCHAIN            keychain holding the identities (default: search list)
  APPLE_ID, APPLE_TEAM_ID, APPLE_APP_PASSWORD
                                 notarize + staple the pkg and dmg with `xcrun notarytool`
                                 (only when both Developer ID identities are set)
EOF
}

BINARY=""
VERSION=""
ARCH=""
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

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "error: macOS packaging requires macOS (pkgbuild, productbuild, hdiutil, codesign)" >&2
    exit 1
fi

if [[ ! -f "${BINARY}" ]]; then
    echo "error: binary not found: ${BINARY}" >&2
    exit 1
fi
if [[ ! -x "${BINARY}" ]]; then
    echo "error: binary is not executable: ${BINARY}" >&2
    exit 1
fi
BINARY="$(cd "$(dirname "${BINARY}")" && pwd)/$(basename "${BINARY}")"

BIN_ARCHS="$(lipo -archs "${BINARY}")"
echo "==> Binary architectures: ${BIN_ARCHS}"
if [[ -z "${ARCH}" ]]; then
    if [[ " ${BIN_ARCHS} " == *" arm64 "* && " ${BIN_ARCHS} " == *" x86_64 "* ]]; then
        ARCH="universal"
    else
        ARCH="${BIN_ARCHS}"
    fi
fi
case "${ARCH}" in
    universal)
        for a in arm64 x86_64; do
            if [[ " ${BIN_ARCHS} " != *" ${a} "* ]]; then
                echo "error: --arch universal but binary lacks ${a} (has: ${BIN_ARCHS})" >&2
                exit 1
            fi
        done
        ;;
    arm64|aarch64)
        ARCH="arm64"
        ;;
    x86_64)
        ;;
    *)
        echo "error: unsupported --arch '${ARCH}' (expected universal, arm64, aarch64, or x86_64)" >&2
        exit 2
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PKG_SRC="${REPO_ROOT}/packaging/macos"
PKG_ID="com.microhealth.tuerillm"

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

RAW_BIN_NAME="tuerillm-macos-${ARCH}"
TARBALL_NAME="tuerillm-${VERSION}-macos-${ARCH}.tar.gz"
PKG_NAME="TueriLLM-${VERSION}-macos-${ARCH}.pkg"
DMG_NAME="TueriLLM-${VERSION}-macos-${ARCH}.dmg"
RAW_BIN_PATH="${OUT_DIR}/${RAW_BIN_NAME}"
TARBALL_PATH="${OUT_DIR}/${TARBALL_NAME}"
PKG_PATH="${OUT_DIR}/${PKG_NAME}"
DMG_PATH="${OUT_DIR}/${DMG_NAME}"
CHECKSUMS_PATH="${OUT_DIR}/SHA256SUMS.txt"

# ---------------------------------------------------------------------------
# Signing configuration
# ---------------------------------------------------------------------------
APP_IDENTITY="${MACOS_SIGN_APP_IDENTITY:--}"
INSTALLER_IDENTITY="${MACOS_SIGN_INSTALLER_IDENTITY:-}"
KEYCHAIN_ARGS=()
if [[ -n "${MACOS_SIGN_KEYCHAIN:-}" ]]; then
    KEYCHAIN_ARGS=(--keychain "${MACOS_SIGN_KEYCHAIN}")
fi

NOTARIZE="false"
if [[ "${APP_IDENTITY}" != "-" && -n "${INSTALLER_IDENTITY}" \
      && -n "${APPLE_ID:-}" && -n "${APPLE_TEAM_ID:-}" && -n "${APPLE_APP_PASSWORD:-}" ]]; then
    NOTARIZE="true"
fi

if [[ "${APP_IDENTITY}" == "-" ]]; then
    echo "==> Signing: ad-hoc (no Developer ID identity configured)"
else
    echo "==> Signing: ${APP_IDENTITY}"
fi
if [[ -n "${INSTALLER_IDENTITY}" ]]; then
    echo "==> Installer signing: ${INSTALLER_IDENTITY}"
else
    echo "==> Installer signing: none (unsigned pkg)"
fi
echo "==> Notarization: ${NOTARIZE}"

# codesign_path <path> -- Developer ID with hardened runtime + timestamp, or ad-hoc.
codesign_path() {
    local target="$1"
    if [[ "${APP_IDENTITY}" == "-" ]]; then
        codesign --force --sign - "${target}"
    else
        codesign --force --sign "${APP_IDENTITY}" ${KEYCHAIN_ARGS[@]+"${KEYCHAIN_ARGS[@]}"} \
            --options runtime --timestamp "${target}"
    fi
    codesign --verify --strict --verbose=2 "${target}"
}

# notarize_and_staple <path>
notarize_and_staple() {
    local target="$1"
    echo "==> Notarizing $(basename "${target}")"
    xcrun notarytool submit "${target}" \
        --apple-id "${APPLE_ID}" \
        --team-id "${APPLE_TEAM_ID}" \
        --password "${APPLE_APP_PASSWORD}" \
        --wait --timeout 30m
    xcrun stapler staple "${target}"
    xcrun stapler validate "${target}"
}

subst() {
    # subst <template> <output>
    sed -e "s|@VERSION@|${VERSION}|g" -e "s|@COMPONENT_PKG@|tuerillm-component.pkg|g" "$1" > "$2"
}

# ---------------------------------------------------------------------------
# 1. Signed binary + shell completions
# ---------------------------------------------------------------------------
echo "==> Staging TueriLLM ${VERSION} (macos-${ARCH})"
SIGNED_BIN="${WORK_DIR}/tuerillm"
install -m 0755 "${BINARY}" "${SIGNED_BIN}"
codesign_path "${SIGNED_BIN}"

COMPLETIONS_DIR="${WORK_DIR}/completions"
mkdir -p "${COMPLETIONS_DIR}"
echo "==> Generating shell completions"
"${SIGNED_BIN}" completions bash > "${COMPLETIONS_DIR}/tuerillm.bash"
"${SIGNED_BIN}" completions zsh  > "${COMPLETIONS_DIR}/_tuerillm"
"${SIGNED_BIN}" completions fish > "${COMPLETIONS_DIR}/tuerillm.fish"
for comp_file in "${COMPLETIONS_DIR}"/*; do
    if [[ ! -s "${comp_file}" ]]; then
        echo "error: generated completion file is empty: ${comp_file}" >&2
        exit 1
    fi
    chmod 0644 "${comp_file}"
done

# ---------------------------------------------------------------------------
# 2. Standalone binary + tarball
# ---------------------------------------------------------------------------
echo "==> Copying standalone binary: ${RAW_BIN_NAME}"
install -m 0755 "${SIGNED_BIN}" "${RAW_BIN_PATH}"

TAR_ROOT="tuerillm-${VERSION}-macos-${ARCH}"
TAR_STAGE="${WORK_DIR}/tar/${TAR_ROOT}"
mkdir -p "${TAR_STAGE}/completions"
install -m 0755 "${SIGNED_BIN}" "${TAR_STAGE}/tuerillm"
install -m 0644 "${REPO_ROOT}/LICENSE" "${TAR_STAGE}/LICENSE"
install -m 0644 "${REPO_ROOT}/README.md" "${TAR_STAGE}/README.md"
install -m 0644 "${REPO_ROOT}/tuerillm.example.toml" "${TAR_STAGE}/tuerillm.example.toml"
cp -p "${COMPLETIONS_DIR}"/* "${TAR_STAGE}/completions/"

# COPYFILE_DISABLE=1 prevents AppleDouble ._* metadata entries on macOS BSD tar.
echo "==> Building tarball: ${TARBALL_NAME}"
COPYFILE_DISABLE=1 tar -czf "${TARBALL_PATH}" -C "${WORK_DIR}/tar" "${TAR_ROOT}"

# ---------------------------------------------------------------------------
# 3. TueriLLM.app launcher (opens Terminal running `tuerillm`)
# ---------------------------------------------------------------------------
echo "==> Building TueriLLM.app launcher"
APP_DIR="${WORK_DIR}/app/TueriLLM.app"
mkdir -p "${APP_DIR}/Contents/MacOS" "${APP_DIR}/Contents/Resources"
subst "${PKG_SRC}/app/Info.plist.in" "${APP_DIR}/Contents/Info.plist"
plutil -lint "${APP_DIR}/Contents/Info.plist"
printf 'APPL????' > "${APP_DIR}/Contents/PkgInfo"
install -m 0755 "${PKG_SRC}/app/TueriLLM" "${APP_DIR}/Contents/MacOS/TueriLLM"
install -m 0755 "${PKG_SRC}/app/tuerillm.command" "${APP_DIR}/Contents/Resources/tuerillm.command"

# Best-effort icon from packaging/tuerillm.svg (Quick Look renders SVG; skipped if unavailable).
ICON_SRC="${REPO_ROOT}/packaging/tuerillm.svg"
ICON_WORK="${WORK_DIR}/icon"
mkdir -p "${ICON_WORK}"
if perl -e 'alarm 60; exec @ARGV' qlmanage -t -s 1024 -o "${ICON_WORK}" "${ICON_SRC}" >/dev/null 2>&1 \
    && [[ -s "${ICON_WORK}/tuerillm.svg.png" ]]; then
    ICONSET="${ICON_WORK}/TueriLLM.iconset"
    mkdir -p "${ICONSET}"
    icon_ok="true"
    for size in 16 32 128 256 512; do
        sips -z "${size}" "${size}" "${ICON_WORK}/tuerillm.svg.png" \
            --out "${ICONSET}/icon_${size}x${size}.png" >/dev/null || icon_ok="false"
        sips -z "$((size * 2))" "$((size * 2))" "${ICON_WORK}/tuerillm.svg.png" \
            --out "${ICONSET}/icon_${size}x${size}@2x.png" >/dev/null || icon_ok="false"
    done
    if [[ "${icon_ok}" == "true" ]] \
        && iconutil -c icns -o "${APP_DIR}/Contents/Resources/TueriLLM.icns" "${ICONSET}"; then
        echo "    app icon generated"
    else
        echo "    warning: icon conversion failed; app will use the generic icon" >&2
        rm -f "${APP_DIR}/Contents/Resources/TueriLLM.icns"
    fi
else
    echo "    warning: could not render ${ICON_SRC}; app will use the generic icon" >&2
fi

codesign_path "${APP_DIR}"

# ---------------------------------------------------------------------------
# 4. Installer package (pkgbuild component + productbuild distribution)
# ---------------------------------------------------------------------------
echo "==> Building installer package: ${PKG_NAME}"
PKG_ROOT="${WORK_DIR}/pkgroot"
PREFIX_DIR="${PKG_ROOT}/usr/local/tuerillm"
mkdir -p "${PREFIX_DIR}/bin" "${PREFIX_DIR}/completions" "${PKG_ROOT}/Applications"
chmod 0755 "${PKG_ROOT}" "${PKG_ROOT}/usr" "${PKG_ROOT}/usr/local" "${PREFIX_DIR}" \
    "${PREFIX_DIR}/bin" "${PREFIX_DIR}/completions" "${PKG_ROOT}/Applications"
install -m 0755 "${SIGNED_BIN}" "${PREFIX_DIR}/bin/tuerillm"
cp -p "${COMPLETIONS_DIR}"/* "${PREFIX_DIR}/completions/"
install -m 0644 "${REPO_ROOT}/LICENSE" "${PREFIX_DIR}/LICENSE"
install -m 0644 "${REPO_ROOT}/README.md" "${PREFIX_DIR}/README.md"
install -m 0644 "${REPO_ROOT}/tuerillm.example.toml" "${PREFIX_DIR}/tuerillm.example.toml"
install -m 0755 "${PKG_SRC}/uninstall.sh" "${PREFIX_DIR}/uninstall.sh"
ditto "${APP_DIR}" "${PKG_ROOT}/Applications/TueriLLM.app"

PKG_SCRIPTS="${WORK_DIR}/pkgscripts"
mkdir -p "${PKG_SCRIPTS}"
install -m 0755 "${PKG_SRC}/scripts/postinstall" "${PKG_SCRIPTS}/postinstall"

# Never let Installer "relocate" the app to another copy with the same bundle id
# (for example the one inside the mounted DMG): always install to /Applications.
COMPONENT_PLIST="${WORK_DIR}/component.plist"
pkgbuild --analyze --root "${PKG_ROOT}" "${COMPONENT_PLIST}"
i=0
while /usr/libexec/PlistBuddy -c "Print :${i}" "${COMPONENT_PLIST}" >/dev/null 2>&1; do
    /usr/libexec/PlistBuddy -c "Set :${i}:BundleIsRelocatable false" "${COMPONENT_PLIST}"
    /usr/libexec/PlistBuddy -c "Set :${i}:BundleIsVersionChecked false" "${COMPONENT_PLIST}"
    /usr/libexec/PlistBuddy -c "Set :${i}:BundleOverwriteAction upgrade" "${COMPONENT_PLIST}"
    i=$((i + 1))
done
plutil -p "${COMPONENT_PLIST}"

PKG_BUILD_DIR="${WORK_DIR}/pkgbuild"
mkdir -p "${PKG_BUILD_DIR}"
pkgbuild \
    --root "${PKG_ROOT}" \
    --component-plist "${COMPONENT_PLIST}" \
    --scripts "${PKG_SCRIPTS}" \
    --identifier "${PKG_ID}" \
    --version "${VERSION}" \
    --install-location / \
    --ownership recommended \
    "${PKG_BUILD_DIR}/tuerillm-component.pkg"

PKG_RES="${WORK_DIR}/pkgresources"
mkdir -p "${PKG_RES}"
for page in welcome readme conclusion; do
    subst "${PKG_SRC}/resources/${page}.html" "${PKG_RES}/${page}.html"
done
install -m 0644 "${REPO_ROOT}/LICENSE" "${PKG_RES}/LICENSE.txt"
subst "${PKG_SRC}/distribution.xml.in" "${WORK_DIR}/distribution.xml"

UNSIGNED_PKG="${WORK_DIR}/unsigned.pkg"
productbuild \
    --distribution "${WORK_DIR}/distribution.xml" \
    --resources "${PKG_RES}" \
    --package-path "${PKG_BUILD_DIR}" \
    "${UNSIGNED_PKG}"

if [[ -n "${INSTALLER_IDENTITY}" ]]; then
    productsign --sign "${INSTALLER_IDENTITY}" ${KEYCHAIN_ARGS[@]+"${KEYCHAIN_ARGS[@]}"} --timestamp \
        "${UNSIGNED_PKG}" "${PKG_PATH}"
else
    cp "${UNSIGNED_PKG}" "${PKG_PATH}"
fi
pkgutil --check-signature "${PKG_PATH}" || true

if [[ "${NOTARIZE}" == "true" ]]; then
    notarize_and_staple "${PKG_PATH}"
fi

# ---------------------------------------------------------------------------
# 5. Disk image
# ---------------------------------------------------------------------------
echo "==> Building disk image: ${DMG_NAME}"
DMG_STAGE="${WORK_DIR}/dmg"
mkdir -p "${DMG_STAGE}"
cp -p "${PKG_PATH}" "${DMG_STAGE}/Install TueriLLM.pkg"
ditto "${APP_DIR}" "${DMG_STAGE}/TueriLLM.app"
ln -s /Applications "${DMG_STAGE}/Applications"
subst "${PKG_SRC}/dmg/README.txt" "${DMG_STAGE}/README.txt"
install -m 0644 "${REPO_ROOT}/LICENSE" "${DMG_STAGE}/LICENSE.txt"

rm -f "${DMG_PATH}"
# hdiutil occasionally fails with "Resource busy" on CI runners; retry a few times.
for attempt in 1 2 3 4 5; do
    if hdiutil create \
        -volname "TueriLLM ${VERSION}" \
        -srcfolder "${DMG_STAGE}" \
        -fs HFS+ \
        -format UDZO \
        -imagekey zlib-level=9 \
        -ov \
        "${DMG_PATH}"; then
        break
    fi
    if [[ "${attempt}" -eq 5 ]]; then
        echo "error: hdiutil create failed after ${attempt} attempts" >&2
        exit 1
    fi
    echo "    hdiutil create failed (attempt ${attempt}); retrying in 10s" >&2
    sleep 10
done

if [[ "${APP_IDENTITY}" != "-" ]]; then
    codesign --force --sign "${APP_IDENTITY}" ${KEYCHAIN_ARGS[@]+"${KEYCHAIN_ARGS[@]}"} --timestamp "${DMG_PATH}"
    codesign --verify --strict --verbose=2 "${DMG_PATH}"
fi
if [[ "${NOTARIZE}" == "true" ]]; then
    notarize_and_staple "${DMG_PATH}"
fi
hdiutil verify "${DMG_PATH}"

# ---------------------------------------------------------------------------
# 6. Checksums
# ---------------------------------------------------------------------------
echo "==> Generating SHA256SUMS.txt"
(
    cd "${OUT_DIR}"
    LC_ALL=C shasum -a 256 \
        "${RAW_BIN_NAME}" \
        "${TARBALL_NAME}" \
        "${PKG_NAME}" \
        "${DMG_NAME}" \
        | LC_ALL=C sort -k2 > "${CHECKSUMS_PATH}"
)

# ---------------------------------------------------------------------------
# 7. Verify artifacts
# ---------------------------------------------------------------------------
echo "==> Verifying artifacts"

echo "--- Standalone binary --version / archs / signature ---"
GOT_VER="$("${RAW_BIN_PATH}" --version)"
echo "${GOT_VER}"
if ! grep -Fq "${VERSION}" <<< "${GOT_VER}"; then
    echo "error: binary version '${GOT_VER}' does not contain expected '${VERSION}'" >&2
    exit 1
fi
lipo -info "${RAW_BIN_PATH}"
codesign --display --verbose=2 "${RAW_BIN_PATH}" 2>&1 | sed 's/^/    /'

echo "--- Tarball contents ---"
tar -tzf "${TARBALL_PATH}"

echo "--- Installer package payload ---"
pkgutil --payload-files "${PKG_BUILD_DIR}/tuerillm-component.pkg" | sed 's/^/    /'

echo "--- SHA256SUMS.txt verification ---"
(
    cd "${OUT_DIR}"
    shasum -a 256 -c SHA256SUMS.txt
)

echo "==> All macOS artifacts built and verified in ${OUT_DIR}"
ls -lh "${OUT_DIR}"
