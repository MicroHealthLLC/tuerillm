#!/bin/bash
# Completely remove TueriLLM from this Mac: the pkg install (/usr/local/tuerillm and its links),
# the app (/Applications and ~/Applications), the user install (~/.local/bin), PATH blocks in
# shell rc files, settings, logs, downloaded models and the installer receipt.
#
# Works without the tuerillm binary. Run it from Terminal, or double-click
# "Uninstall TueriLLM.command" (in the disk image and in /usr/local/tuerillm).
#
#   uninstall.sh [--yes] [--keep-models] [--dry-run]
#
# Dragging TueriLLM.app to the Trash cannot run code, so it leaves the rest behind; this script
# (or `tuerillm uninstall`) is the complete way.
set -euo pipefail

# Opened by double-click as "Uninstall TueriLLM.command": keep the window until a key is pressed.
case "$(basename "$0")" in
    *.command)
        trap 'echo; read -r -n 1 -s -p "Press any key to close this window..." || true; echo' EXIT
        ;;
esac

YES=0
KEEP_MODELS=0
DRY=0
for arg in "$@"; do
    case "${arg}" in
        -y | --yes) YES=1 ;;
        --keep-models) KEEP_MODELS=1 ;;
        --dry-run) DRY=1 ;;
        -h | --help)
            sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown option: ${arg}" >&2
            exit 2
            ;;
    esac
done

# Whose files: the person who ran sudo, not root.
if [[ "${EUID}" -eq 0 ]]; then
    TARGET_USER="${SUDO_USER:-$(stat -f %Su /dev/console 2>/dev/null || true)}"
else
    TARGET_USER="$(id -un)"
fi
if [[ -z "${TARGET_USER}" || "${TARGET_USER}" == "root" ]]; then
    USER_HOME=""
else
    if [[ "${EUID}" -ne 0 ]]; then
        USER_HOME="${HOME}"
    else
        USER_HOME="$(dscl . -read "/Users/${TARGET_USER}" NFSHomeDirectory 2>/dev/null | awk '{print $2}' || true)"
        [[ -n "${USER_HOME}" ]] || USER_HOME="/Users/${TARGET_USER}"
    fi
fi

# Everything that may exist. Only paths named for TueriLLM are ever listed.
SYSTEM_PATHS=(
    /usr/local/bin/tuerillm
    /usr/local/bin/tllm
    /usr/local/share/zsh/site-functions/_tuerillm
    /usr/local/etc/bash_completion.d/tuerillm
    /usr/local/share/fish/vendor_completions.d/tuerillm.fish
    /Applications/TueriLLM.app
    /usr/local/tuerillm
)
USER_PATHS=()
MODEL_PATHS=()
if [[ -n "${USER_HOME}" ]]; then
    USER_PATHS=(
        "${USER_HOME}/.local/bin/tuerillm"
        "${USER_HOME}/.local/bin/tllm"
        "${USER_HOME}/.config/fish/conf.d/tuerillm.fish"
        "${USER_HOME}/.local/share/bash-completion/completions/tuerillm"
        "${USER_HOME}/.local/share/zsh/site-functions/_tuerillm"
        "${USER_HOME}/.config/fish/completions/tuerillm.fish"
        "${USER_HOME}/.config/tuerillm"
        "${USER_HOME}/.cache/tuerillm"
        "${USER_HOME}/Applications/TueriLLM.app"
        "${USER_HOME}/Library/Application Support/TueriLLM"
        "${USER_HOME}/Library/Application Support/tuerillm"
        "${USER_HOME}/Library/Application Support/com.microhealth.tuerillm"
        "${USER_HOME}/Library/Preferences/com.microhealth.tuerillm.plist"
        "${USER_HOME}/Library/Caches/com.microhealth.tuerillm"
        "${USER_HOME}/Library/Caches/TueriLLM"
        "${USER_HOME}/Library/Logs/TueriLLM"
        "${USER_HOME}/Library/HTTPStorages/com.microhealth.tuerillm"
        "${USER_HOME}/Library/Saved Application State/com.microhealth.tuerillm.savedState"
    )
    if [[ -d "${USER_HOME}/.tuerillm" || -L "${USER_HOME}/.tuerillm" ]]; then
        if [[ "${KEEP_MODELS}" -eq 1 ]]; then
            # Everything in the data folder except models (the default models folder).
            for entry in "${USER_HOME}/.tuerillm"/* "${USER_HOME}/.tuerillm"/.[!.]*; do
                [[ -e "${entry}" || -L "${entry}" ]] || continue
                [[ "$(basename "${entry}")" == "models" ]] && continue
                USER_PATHS+=("${entry}")
            done
        else
            USER_PATHS+=("${USER_HOME}/.tuerillm")
            MODEL_PATHS+=("${USER_HOME}/.tuerillm/models")
        fi
    fi
fi
RC_FILES=()
if [[ -n "${USER_HOME}" ]]; then
    for f in .zshrc .zprofile .zshenv .bashrc .bash_profile .profile; do
        if [[ -f "${USER_HOME}/${f}" ]] && grep -q '^# >>> tuerillm >>>$' "${USER_HOME}/${f}"; then
            RC_FILES+=("${USER_HOME}/${f}")
        fi
    done
fi

size_of() { du -sk "$1" 2>/dev/null | awk '{printf "%.1f MB", $1/1024}'; }

# Refuse anything that is not clearly TueriLLM's.
is_ours() {
    local base
    base="$(basename "$1")"
    case "$(printf '%s' "${base}" | tr '[:upper:]' '[:lower:]')" in
        *tuerillm* | tllm) return 0 ;;
    esac
    case "$1" in
        */.tuerillm/*) return 0 ;;
    esac
    return 1
}

FOUND_SYSTEM=()
FOUND_USER=()
for p in "${SYSTEM_PATHS[@]}"; do
    if [[ -e "${p}" || -L "${p}" ]]; then FOUND_SYSTEM+=("${p}"); fi
done
if [[ ${#USER_PATHS[@]} -gt 0 ]]; then
    for p in "${USER_PATHS[@]}"; do
        if [[ -e "${p}" || -L "${p}" ]]; then FOUND_USER+=("${p}"); fi
    done
fi

if [[ ${#FOUND_SYSTEM[@]} -eq 0 && ${#FOUND_USER[@]} -eq 0 && ${#RC_FILES[@]} -eq 0 ]]; then
    echo "Nothing to remove: no TueriLLM files were found."
    exit 0
fi

echo "TueriLLM will be removed from this Mac:"
echo
for p in ${FOUND_SYSTEM[@]+"${FOUND_SYSTEM[@]}"} ${FOUND_USER[@]+"${FOUND_USER[@]}"}; do
    printf '  %10s  %s\n' "$(size_of "${p}")" "${p}"
done
for f in ${RC_FILES[@]+"${RC_FILES[@]}"}; do
    printf '  %10s  PATH block in %s\n' "" "${f}"
done
if [[ ${#MODEL_PATHS[@]} -gt 0 && -d "${MODEL_PATHS[0]}" ]]; then
    echo
    echo "  Downloaded models: $(size_of "${MODEL_PATHS[0]}") (use --keep-models to keep them)"
fi
echo

if [[ "${DRY}" -eq 1 ]]; then
    echo "Dry run: nothing was removed."
    exit 0
fi
if [[ "${YES}" -ne 1 ]]; then
    if [[ ! -t 0 ]]; then
        echo "Not removing anything: no terminal to ask on. Re-run with --yes." >&2
        exit 1
    fi
    read -r -p "Remove all of this? [y/N] " answer
    case "${answer}" in
        y | Y | yes | YES) ;;
        *)
            echo "Cancelled; nothing was removed."
            exit 0
            ;;
    esac
fi

# System files need root: ask for it once.
if [[ ${#FOUND_SYSTEM[@]} -gt 0 && "${EUID}" -ne 0 ]]; then
    echo "Administrator rights are needed for /usr/local and /Applications."
    again=(--yes)
    if [[ "${KEEP_MODELS}" -eq 1 ]]; then again+=(--keep-models); fi
    exec sudo -- "$0" "${again[@]}"
fi

# Stop this user's running servers first (graceful: they unload the model and exit).
pids="$(pgrep ${TARGET_USER:+-u "${TARGET_USER}"} -f 'tuerillm.* serve' 2>/dev/null || true)"
if [[ -n "${pids}" ]]; then
    echo "Stopping the TueriLLM server..."
    # shellcheck disable=SC2086
    kill -TERM ${pids} 2>/dev/null || true
    for _ in $(seq 1 40); do
        sleep 1
        pgrep ${TARGET_USER:+-u "${TARGET_USER}"} -f 'tuerillm.* serve' >/dev/null 2>&1 || break
    done
fi

for p in ${FOUND_SYSTEM[@]+"${FOUND_SYSTEM[@]}"} ${FOUND_USER[@]+"${FOUND_USER[@]}"}; do
    if is_ours "${p}"; then
        rm -rf -- "${p}"
    else
        echo "Refusing to remove ${p}: not a TueriLLM path." >&2
    fi
done

# PATH blocks: rewrite in place so the file keeps its owner and mode.
for f in ${RC_FILES[@]+"${RC_FILES[@]}"}; do
    tmp="$(mktemp)"
    awk '/^# >>> tuerillm >>>$/ {skip=1; next} /^# <<< tuerillm <<<$/ {skip=0; next} !skip' "${f}" >"${tmp}"
    cat "${tmp}" >"${f}"
    rm -f "${tmp}"
done

pkgutil --forget com.microhealth.tuerillm >/dev/null 2>&1 || true

echo
echo "TueriLLM has been removed."
echo "If this Terminal still finds tuerillm or tllm, run: hash -r   (or open a new window)."
if [[ "${KEEP_MODELS}" -eq 1 ]]; then
    echo "Downloaded models were kept in ${USER_HOME}/.tuerillm/models."
fi
