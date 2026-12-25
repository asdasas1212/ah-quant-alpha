#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export HTTPS_PROXY="${HTTPS_PROXY:-socks5h://127.0.0.1:7897}"
export HTTP_PROXY="${HTTP_PROXY:-socks5h://127.0.0.1:7897}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! gh auth status >/dev/null 2>&1; then
    echo "Starting GitHub browser OAuth login..."
    gh auth login -h github.com -p https --web --clipboard --insecure-storage
fi

gh auth setup-git
GH_USER="$(gh api user -q .login)"
# Update commit author to match authenticated GitHub username if desired
echo "Authenticated as GitHub user: ${GH_USER}"

if gh repo view "${GH_USER}/ah-quant-alpha" >/dev/null 2>&1; then
    git remote set-url origin "https://github.com/${GH_USER}/ah-quant-alpha.git" 2>/dev/null || \
        git remote add origin "https://github.com/${GH_USER}/ah-quant-alpha.git"
    git push -u origin main
else
    gh repo create ah-quant-alpha --public \
        --description "A+H Share Structural Multi-Factor Quant Strategy & Institutional Paper Trading Engine (2024-2026)" \
        --source=. --remote=origin --push
fi

echo "✅ Successfully pushed to https://github.com/${GH_USER}/ah-quant-alpha"
