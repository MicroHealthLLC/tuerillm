#!/bin/bash
# Run by Terminal.app when TueriLLM.app is opened.
SELF_DIR="$(cd "$(dirname "$0")" && pwd)"
# The registered copy first (`tuerillm install`, done automatically on first launch):
# `tuerillm update` keeps it current, so the app opens the newest version.
for candidate in \
    "${HOME}/.local/bin/tuerillm" \
    /usr/local/bin/tuerillm \
    /usr/local/tuerillm/bin/tuerillm \
    "${SELF_DIR}/tuerillm" \
    /opt/homebrew/bin/tuerillm \
    "$(command -v tuerillm 2>/dev/null)"; do
    if [[ -n "${candidate}" && -x "${candidate}" ]]; then
        clear
        # Run (not exec) so quitting TueriLLM drops you at a normal shell prompt in
        # this window instead of ending the Terminal session ("[Process completed]").
        "${candidate}" "$@"
        cd "${HOME}" || true
        "${SHELL:-/bin/zsh}" -l
        # `exit` in that shell closes this window instead of leaving "[Process completed]".
        tty_path="$(tty 2>/dev/null)"
        if [[ -n "${tty_path}" && "${tty_path}" != "not a tty" ]]; then
            (sleep 0.3
             osascript - "${tty_path}" >/dev/null 2>&1 <<'APPLESCRIPT'
on run argv
    set wanted to item 1 of argv
    tell application "Terminal"
        repeat with w in windows
            repeat with t in tabs of w
                if tty of t is wanted then
                    close w
                    return
                end if
            end repeat
        end repeat
    end tell
end run
APPLESCRIPT
            ) &
            disown
        fi
        exit 0
    fi
done

echo "TueriLLM binary not found."
echo
echo "Drag TueriLLM.app from the disk image into your Applications folder,"
echo "or install the CLI package (TueriLLM-*-macos-universal.pkg)."
echo
read -r -n 1 -s -p "Press any key to close this window..."
echo
