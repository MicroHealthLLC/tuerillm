#!/bin/sh
set -eu

if ! getent group tuerillm >/dev/null 2>&1; then
    groupadd --system tuerillm
fi

if ! getent passwd tuerillm >/dev/null 2>&1; then
    nologin_shell="/usr/sbin/nologin"
    if [ ! -x "${nologin_shell}" ]; then
        if [ -x "/sbin/nologin" ]; then
            nologin_shell="/sbin/nologin"
        else
            nologin_shell="/bin/false"
        fi
    fi
    useradd \
        --system \
        --gid tuerillm \
        --home-dir /var/lib/tuerillm \
        --no-create-home \
        --shell "${nologin_shell}" \
        --comment "TueriLLM inference server" \
        tuerillm
fi

install -d -m 0750 -o tuerillm -g tuerillm /var/lib/tuerillm
install -d -m 0750 -o tuerillm -g tuerillm /var/lib/tuerillm/models

if command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
    systemctl daemon-reload >/dev/null 2>&1 || true
fi
