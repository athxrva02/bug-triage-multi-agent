#!/usr/bin/env bash
# Idempotent setup script for Ubuntu/Debian Linux hosts running SWE-bench evals
# under gVisor (runsc). Never falls back to runc.
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "ERROR: gVisor (runsc) requires a Linux host (detected: $(uname -s))." >&2
  exit 1
fi

echo "==> Installing base dependencies and Docker..."
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl gnupg git apt-transport-https

if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER" || true
fi

echo "==> Installing gVisor (runsc)..."
if ! command -v runsc >/dev/null 2>&1; then
  curl -fsSL https://gvisor.dev/archive.key | sudo gpg --dearmor -o /usr/share/keyrings/gvisor-archive-keyring.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/gvisor-archive-keyring.gpg] https://storage.googleapis.com/gvisor/releases release main" \
    | sudo tee /etc/apt/sources.list.d/gvisor.list >/dev/null
  sudo apt-get update -y
  sudo apt-get install -y runsc
fi

echo "==> Registering runsc with Docker daemon..."
sudo runsc install
sudo systemctl restart docker

echo "==> Verifying gVisor Sentry kernel isolation..."
docker run --rm --runtime=runsc alpine cat /proc/version

echo "==> Installing uv and syncing Python 3.12 environment..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --extra dev
echo "==> Setup complete. Run scripts/run_eval.sh <slice.jsonl> to benchmark."
