#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$ROOT_DIR/.venv/bin/python"
VENV_UVICORN="$ROOT_DIR/.venv/bin/uvicorn"
LOG_DIR="$ROOT_DIR/logs"
RUNTIME_DIR="$ROOT_DIR/data/runtime"
AGENT_DIR="$HOME/Library/LaunchAgents"
UID_NUM="$(id -u)"

mkdir -p "$LOG_DIR" "$RUNTIME_DIR" "$AGENT_DIR"

# 1. Ensure 3-year research report, 90-day walk-forward book, and Monday pending orders are up to date
"$VENV_PY" "$ROOT_DIR/scripts/run_research.py"

# 2. Install & load macOS LaunchAgents so daemon + dashboard stay alive overnight, tomorrow, and Monday open
cat > "$AGENT_DIR/com.ahquant.daemon.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.ahquant.daemon</string>
    <key>ProgramArguments</key>
    <array>
        <string>${VENV_PY}</string>
        <string>-m</string>
        <string>ah_quant.runner.paper_daemon</string>
    </array>
    <key>WorkingDirectory</key>
    <string>${ROOT_DIR}</string>
    <key>KeepAlive</key>
    <true/>
    <key>RunAtLoad</key>
    <true/>
    <key>StandardOutPath</key>
    <string>${LOG_DIR}/paper_daemon.log</string>
    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/paper_daemon.err.log</string>
</dict>
</plist>
EOF

cat > "$AGENT_DIR/com.ahquant.dashboard.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.ahquant.dashboard</string>
    <key>ProgramArguments</key>
    <array>
        <string>${VENV_UVICORN}</string>
        <string>ah_quant.dashboard.app:app</string>
        <string>--host</string>
        <string>127.0.0.1</string>
        <string>--port</string>
        <string>8688</string>
    </array>
    <key>WorkingDirectory</key>
    <string>${ROOT_DIR}</string>
    <key>KeepAlive</key>
    <true/>
    <key>RunAtLoad</key>
    <true/>
    <key>StandardOutPath</key>
    <string>${LOG_DIR}/dashboard.log</string>
    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/dashboard.err.log</string>
</dict>
</plist>
EOF

for svc in "com.ahquant.daemon" "com.ahquant.dashboard"; do
    launchctl bootout "gui/${UID_NUM}" "$AGENT_DIR/${svc}.plist" 2>/dev/null || true
    launchctl bootstrap "gui/${UID_NUM}" "$AGENT_DIR/${svc}.plist"
done

echo "Paper Trading Daemon & Web Dashboard active via LaunchAgents -> http://127.0.0.1:8688"
