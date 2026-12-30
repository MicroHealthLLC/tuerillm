#!/bin/sh
set -eu

# Only stop and disable the service on actual package removal, not upgrades.
# Debian passes "remove" or "deconfigure"; RPM passes "0" (and "1" on upgrade).
case "${1:-}" in
    remove|deconfigure|0)
        if command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
            systemctl stop tuerillm.service >/dev/null 2>&1 || true
            systemctl disable tuerillm.service >/dev/null 2>&1 || true
            systemctl daemon-reload >/dev/null 2>&1 || true
        fi
        echo "TueriLLM: per-user settings and models (~/.tuerillm, ~/.config/tuerillm) are kept. For a complete removal run 'tuerillm uninstall --yes' as each user BEFORE removing the package." >&2
        ;;
esac
