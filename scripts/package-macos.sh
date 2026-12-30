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
  - TueriLLM-<ver>-macos-<arch>.dmg            drag-to-Applications disk image (self-contained TueriLLM.app)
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
# 3. Self-contained TueriLLM.app (bundles signed universal binary + HIG icon)
# ---------------------------------------------------------------------------
echo "==> Building self-contained TueriLLM.app"
APP_DIR="${WORK_DIR}/app/TueriLLM.app"
mkdir -p "${APP_DIR}/Contents/MacOS" "${APP_DIR}/Contents/Resources"
subst "${PKG_SRC}/app/Info.plist.in" "${APP_DIR}/Contents/Info.plist"
plutil -lint "${APP_DIR}/Contents/Info.plist"
printf 'APPL????' > "${APP_DIR}/Contents/PkgInfo"
install -m 0755 "${PKG_SRC}/app/TueriLLM" "${APP_DIR}/Contents/MacOS/TueriLLM"
install -m 0755 "${PKG_SRC}/app/tuerillm.command" "${APP_DIR}/Contents/Resources/tuerillm.command"
# Bundle the signed binary inside Contents/Resources so drag-to-Applications works standalone.
install -m 0755 "${SIGNED_BIN}" "${APP_DIR}/Contents/Resources/tuerillm"
codesign_path "${APP_DIR}/Contents/Resources/tuerillm"

# Render proper Apple HIG rounded-squircle .icns (824x824 centered inside 1024x1024
# transparent RGBA canvas with subtle drop shadow — zero qlmanage white-box artifacts).
ICON_SRC="${PKG_SRC}/tuerillm-icon.jpg"
if [[ ! -f "${ICON_SRC}" ]]; then
    echo "error: icon source missing: ${ICON_SRC}" >&2
    exit 1
fi
ICON_WORK="${WORK_DIR}/icon"
mkdir -p "${ICON_WORK}"
SQUIRCLE_PNG="${ICON_WORK}/TueriLLM-1024.png"

swift - "${ICON_SRC}" "${SQUIRCLE_PNG}" <<'SWIFT'
import AppKit
import Foundation

let srcPath = CommandLine.arguments[1]
let dstPath = CommandLine.arguments[2]

guard let srcImage = NSImage(contentsOfFile: srcPath),
      let srcRep = NSBitmapImageRep(data: srcImage.tiffRepresentation!) else {
    fputs("error: failed to load icon source\n", stderr)
    exit(1)
}

let canvas: CGFloat = 1024
let inset: CGFloat = 100 // Apple HIG: 824x824 icon centered in 1024x1024
let iconRect = NSRect(x: inset, y: inset, width: canvas - 2 * inset, height: canvas - 2 * inset)
let radius: CGFloat = iconRect.width * 0.2237

guard let rep = NSBitmapImageRep(
    bitmapDataPlanes: nil,
    pixelsWide: Int(canvas),
    pixelsHigh: Int(canvas),
    bitsPerSample: 8,
    samplesPerPixel: 4,
    hasAlpha: true,
    isPlanar: false,
    colorSpaceName: .deviceRGB,
    bytesPerRow: 0,
    bitsPerPixel: 0
) else {
    fputs("error: failed to create bitmap context\n", stderr)
    exit(1)
}
rep.size = NSSize(width: canvas, height: canvas)

NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
let ctx = NSGraphicsContext.current!.cgContext
ctx.setAllowsAntialiasing(true)
ctx.setShouldAntialias(true)
ctx.interpolationQuality = .high
ctx.clear(NSRect(x: 0, y: 0, width: canvas, height: canvas))

// Subtle soft macOS icon shadow
let shadow = NSShadow()
shadow.shadowOffset = NSSize(width: 0, height: -12)
shadow.shadowBlurRadius = 24
shadow.shadowColor = NSColor(calibratedWhite: 0.0, alpha: 0.36)

let shape = NSBezierPath(roundedRect: iconRect, xRadius: radius, yRadius: radius)
NSGraphicsContext.saveGraphicsState()
shadow.set()
NSColor(calibratedRed: 0.04, green: 0.08, blue: 0.16, alpha: 1.0).setFill()
shape.fill()
NSGraphicsContext.restoreGraphicsState()

// Clip full-bleed artwork cleanly inside the squircle
NSGraphicsContext.saveGraphicsState()
shape.addClip()
srcRep.draw(in: iconRect)
NSGraphicsContext.restoreGraphicsState()

// Subtle 1.5px inner rim highlight for crisp dark-mode / Liquid Glass edge definition
let rimRect = iconRect.insetBy(dx: 0.75, dy: 0.75)
let rim = NSBezierPath(roundedRect: rimRect, xRadius: radius - 0.75, yRadius: radius - 0.75)
rim.lineWidth = 1.5
NSColor(calibratedWhite: 1.0, alpha: 0.18).setStroke()
rim.stroke()

NSGraphicsContext.restoreGraphicsState()

guard let png = rep.representation(using: .png, properties: [:]) else {
    fputs("error: failed to encode PNG\n", stderr)
    exit(1)
}
try png.write(to: URL(fileURLWithPath: dstPath))
SWIFT

ICONSET="${ICON_WORK}/TueriLLM.iconset"
mkdir -p "${ICONSET}"
for size in 16 32 128 256 512; do
    sips -z "${size}" "${size}" "${SQUIRCLE_PNG}" \
        --out "${ICONSET}/icon_${size}x${size}.png" >/dev/null
    sips -z "$((size * 2))" "$((size * 2))" "${SQUIRCLE_PNG}" \
        --out "${ICONSET}/icon_${size}x${size}@2x.png" >/dev/null
done
ICNS_PATH="${APP_DIR}/Contents/Resources/TueriLLM.icns"
iconutil -c icns -o "${ICNS_PATH}" "${ICONSET}"
if [[ ! -s "${ICNS_PATH}" ]]; then
    echo "error: failed to generate ${ICNS_PATH}" >&2
    exit 1
fi
echo "    app icon generated ($(du -h "${ICNS_PATH}" | cut -f1))"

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
# Double-clickable copy (same script; it removes everything, not just the pkg files).
install -m 0755 "${PKG_SRC}/uninstall.sh" "${PREFIX_DIR}/Uninstall TueriLLM.command"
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
# 5. Styled drag-to-Applications disk image (self-contained TueriLLM.app)
# ---------------------------------------------------------------------------
echo "==> Building drag-to-Applications disk image: ${DMG_NAME}"
VOL_NAME="TueriLLM"
DMG_STAGE="${WORK_DIR}/dmg"
mkdir -p "${DMG_STAGE}/.background"
ditto "${APP_DIR}" "${DMG_STAGE}/TueriLLM.app"
ln -s /Applications "${DMG_STAGE}/Applications"
# Dragging the app to the Trash cannot run code; this is the complete way to uninstall.
install -m 0755 "${PKG_SRC}/uninstall.sh" "${DMG_STAGE}/Uninstall TueriLLM.command"

# Custom mounted-volume icon matching TueriLLM.app
cp "${ICNS_PATH}" "${DMG_STAGE}/.VolumeIcon.icns"

# Build Retina multi-resolution background TIFF (660x440 @1x + 1320x880 @2x, exact 3:2 match)
BG_SRC="${PKG_SRC}/dmg/background.jpg"
if [[ ! -f "${BG_SRC}" ]]; then
    echo "error: DMG background missing: ${BG_SRC}" >&2
    exit 1
fi
BG_1X="${WORK_DIR}/dmg-bg-1x.png"
BG_2X="${WORK_DIR}/dmg-bg-2x.png"
sips -s format png -z 440 660 "${BG_SRC}" --out "${BG_1X}" >/dev/null
sips -s format png -z 880 1320 "${BG_SRC}" --out "${BG_2X}" >/dev/null
tiffutil -cathidpicheck "${BG_1X}" "${BG_2X}" -out "${DMG_STAGE}/.background/background.tiff" >/dev/null

# Stage into a writable UDRW DMG so Finder can persist exact icon positions & background (.DS_Store)
RW_DMG="${WORK_DIR}/tuerillm-rw.dmg"
rm -f "${RW_DMG}" "${DMG_PATH}"
# Size generously: staged contents + 32 MiB headroom for HFS+ metadata/.DS_Store.
STAGED_MB="$(du -sm "${DMG_STAGE}" | awk '{print $1}')"
DMG_MB=$((STAGED_MB + 32))
for attempt in 1 2 3 4 5; do
    if hdiutil create \
        -volname "${VOL_NAME}" \
        -srcfolder "${DMG_STAGE}" \
        -fs HFS+ \
        -fsargs "-c c=64,a=16,e=16" \
        -size "${DMG_MB}m" \
        -format UDRW \
        -ov \
        "${RW_DMG}"; then
        break
    fi
    if [[ "${attempt}" -eq 5 ]]; then
        echo "error: hdiutil create (UDRW) failed after ${attempt} attempts" >&2
        exit 1
    fi
    echo "    hdiutil create failed (attempt ${attempt}); retrying in 10s" >&2
    sleep 10
done

DMG_MNT="${WORK_DIR}/dmg-mnt"
mkdir -p "${DMG_MNT}"
hdiutil attach -readwrite -noverify -noautoopen -mountpoint "${DMG_MNT}" "${RW_DMG}"

# Enable custom volume icon bit (SetFile lives in Xcode CLT; non-fatal if absent)
if command -v SetFile >/dev/null 2>&1; then
    SetFile -c icnC "${DMG_MNT}/.VolumeIcon.icns" || true
    SetFile -a C "${DMG_MNT}" || true
elif [[ -x /usr/bin/SetFile ]]; then
    /usr/bin/SetFile -c icnC "${DMG_MNT}/.VolumeIcon.icns" || true
    /usr/bin/SetFile -a C "${DMG_MNT}" || true
fi

# Style the Finder window (clean 660x440 icon view, zero chrome, TueriLLM.app -> Applications)
if perl -e 'alarm 90; exec @ARGV' osascript - "${VOL_NAME}" <<'APPLESCRIPT'
on run argv
    set volName to item 1 of argv
    tell application "Finder"
        tell disk volName
            open
            set current view of container window to icon view
            set toolbar visible of container window to false
            set statusbar visible of container window to false
            set bounds of container window to {200, 120, 860, 560}
            set theViewOptions to the icon view options of container window
            set arrangement of theViewOptions to not arranged
            set icon size of theViewOptions to 128
            set text size of theViewOptions to 13
            set background picture of theViewOptions to file ".background:background.tiff"
            set position of item "TueriLLM.app" of container window to {165, 215}
            set position of item "Applications" of container window to {495, 215}
            set position of item "Uninstall TueriLLM.command" of container window to {330, 360}
            close
            open
            update without registering applications
            delay 2
            close
        end tell
    end tell
end run
APPLESCRIPT
then
    echo "    Finder DMG layout applied"
else
    echo "    warning: Finder AppleScript styling failed or timed out (headless CI?); continuing with clean DMG" >&2
fi

# Keep .background / .VolumeIcon.icns / .fseventsd hidden and flush metadata
chflags hidden "${DMG_MNT}/.background" "${DMG_MNT}/.VolumeIcon.icns" 2>/dev/null || true
chmod -Rf go-w "${DMG_MNT}" 2>/dev/null || true
sync
for attempt in 1 2 3 4 5; do
    if hdiutil detach "${DMG_MNT}"; then
        break
    fi
    if [[ "${attempt}" -eq 5 ]]; then
        hdiutil detach "${DMG_MNT}" -force
        break
    fi
    sleep 3
done

# Convert to compressed read-only UDZO DMG
for attempt in 1 2 3 4 5; do
    if hdiutil convert "${RW_DMG}" \
        -format UDZO \
        -imagekey zlib-level=9 \
        -o "${DMG_PATH}"; then
        break
    fi
    if [[ "${attempt}" -eq 5 ]]; then
        echo "error: hdiutil convert (UDZO) failed after ${attempt} attempts" >&2
        exit 1
    fi
    sleep 5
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
