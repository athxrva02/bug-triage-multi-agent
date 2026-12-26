#!/usr/bin/env bash
# Install and start real gVisor (runsc) on macOS via Colima's Ubuntu Linux VM.
# Lets you run `make test-int` (including the gVisor sandbox-escape test) and
# SWE-bench evaluations natively on macOS with zero weakened safety rails.
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This script is for macOS. On Linux, use scripts/setup_linux_gvisor.sh." >&2
  exit 1
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "ERROR: Homebrew is required (https://brew.sh)." >&2
  exit 1
fi

echo "==> Installing colima and docker CLI via Homebrew..."
brew install colima docker

echo "==> Starting Colima Ubuntu VM (4 CPU, 8 GB RAM, 40 GB disk)..."
colima start --cpu 4 --memory 8 --disk 40 --runtime docker

echo "==> Installing gVisor (runsc) inside the Colima Linux VM..."
colima ssh -- bash -lc '
  set -euo pipefail
  sudo apt-get update -y
  sudo apt-get install -y apt-transport-https ca-certificates curl gnupg
  if ! command -v runsc >/dev/null 2>&1; then
    curl -fsSL https://gvisor.dev/archive.key | sudo gpg --dearmor -o /usr/share/keyrings/gvisor-archive-keyring.gpg
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/gvisor-archive-keyring.gpg] https://storage.googleapis.com/gvisor/releases release main" \
      | sudo tee /etc/apt/sources.list.d/gvisor.list >/dev/null
    sudo apt-get update -y
    sudo apt-get install -y runsc
  fi
  sudo runsc install
  sudo systemctl restart docker
'

echo "==> Verifying real gVisor Sentry kernel from macOS Docker CLI..."
docker context use colima
docker run --rm --runtime=runsc alpine cat /proc/version

echo "==> Done! Real gVisor (runsc) is active on macOS. Run: make test-int"
