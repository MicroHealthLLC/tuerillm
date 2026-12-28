#!/bin/bash
# Run by Terminal.app when TueriLLM.app is opened.
for candidate in \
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

echo "TueriLLM is not installed yet."
echo
echo "Open the TueriLLM disk image and double-click \"Install TueriLLM.pkg\","
echo "or copy the tuerillm binary to /usr/local/bin."
echo
read -r -n 1 -s -p "Press any key to close this window..."
echo
