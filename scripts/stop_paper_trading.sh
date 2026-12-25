#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="$ROOT_DIR/data/runtime"
UID_NUM="$(id -u)"

for svc in "com.ahquant.daemon" "com.ahquant.dashboard"; do
    PLIST="$HOME/Library/LaunchAgents/${svc}.plist"
    if [ -f "$PLIST" ]; then
        launchctl bootout "gui/${UID_NUM}" "$PLIST" 2>/dev/null || true
        rm -f "$PLIST"
        echo "Unloaded and removed LaunchAgent ${svc}"
    fi
done

for pidfile in "$RUNTIME_DIR/daemon.pid" "$RUNTIME_DIR/dashboard.pid"; do
    if [ -f "$pidfile" ]; then
        PID="$(cat "$pidfile")"
        kill "$PID" 2>/dev/null || true
        rm -f "$pidfile"
        echo "Stopped process $PID"
    fi
done
