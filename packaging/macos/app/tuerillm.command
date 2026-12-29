#!/bin/bash
# Run by Terminal.app when TueriLLM.app is opened.
SELF_DIR="$(cd "$(dirname "$0")" && pwd)"
for candidate in \
    "${SELF_DIR}/tuerillm" \
    /usr/local/bin/tuerillm \
    /usr/local/tuerillm/bin/tuerillm \
    /opt/homebrew/bin/tuerillm \
    "${HOME}/.local/bin/tuerillm" \
    "$(command -v tuerillm 2>/dev/null)"; do
    if [[ -n "${candidate}" && -x "${candidate}" ]]; then
        clear
        exec "${candidate}" "$@"
    fi
done

echo "TueriLLM binary not found."
echo
echo "Drag TueriLLM.app from the disk image into your Applications folder,"
echo "or install the CLI package (TueriLLM-*-macos-universal.pkg)."
echo
read -r -n 1 -s -p "Press any key to close this window..."
echo
