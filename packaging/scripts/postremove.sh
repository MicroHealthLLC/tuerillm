#!/bin/sh
set -eu

# Debian passes "remove", "purge", "upgrade", ...; RPM passes the number of remaining
# installs ("0" on erase, "1" on upgrade).
case "${1:-}" in
    purge)
        # Purge: drop what the package itself created system-wide (the service's models and
        # account). Per-user data in home folders is never touched by a package script; that
        # is `tuerillm uninstall`'s job.
        rm -rf /var/lib/tuerillm
        if command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
            systemctl daemon-reload >/dev/null 2>&1 || true
        fi
        if getent passwd tuerillm >/dev/null 2>&1; then
            userdel tuerillm >/dev/null 2>&1 || true
        fi
        if getent group tuerillm >/dev/null 2>&1; then
            groupdel tuerillm >/dev/null 2>&1 || true
        fi
        ;;
    remove | 0)
        if command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
            systemctl daemon-reload >/dev/null 2>&1 || true
        fi
        ;;
esac
