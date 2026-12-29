#!/bin/bash
# Remove a pkg-installed TueriLLM. Run with: sudo /usr/local/tuerillm/uninstall.sh
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
    echo "Please run as root: sudo $0" >&2
    exit 1
fi

for link_path in \
    /usr/local/bin/tuerillm \
    /usr/local/bin/tllm \
    /usr/local/share/zsh/site-functions/_tuerillm \
    /usr/local/etc/bash_completion.d/tuerillm \
    /usr/local/share/fish/vendor_completions.d/tuerillm.fish; do
    if [[ -L "${link_path}" ]] && [[ "$(readlink "${link_path}")" == /usr/local/tuerillm/* ]]; then
        rm -f "${link_path}"
    fi
done

rm -rf /Applications/TueriLLM.app /usr/local/tuerillm
pkgutil --forget com.microhealth.tuerillm >/dev/null 2>&1 || true
echo "TueriLLM has been removed. Models and settings in your home directory were left in place."
