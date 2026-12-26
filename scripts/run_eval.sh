#!/usr/bin/env bash
# Reproducible SWE-bench Verified evaluation & calibration runner.
# Supports local Linux/Colima gVisor (default) AND platform-agnostic remote_microvm.
#
# Usage:
#   ./scripts/run_eval.sh [swebench_slice.jsonl] [config.yaml]
# If no slice path is given, fetches the deterministic 40-instance stratified
# slice from princeton-nlp/SWE-bench_Verified automatically.
set -euo pipefail

SLICE_JSONL="${1:-eval_results/swebench_verified_40.jsonl}"
CONFIG_YAML="${2:-app/config/default.yaml}"
OUT_DIR="${OUT_DIR:-docs/benchmarks}"

if [[ ! -f "$SLICE_JSONL" ]]; then
  echo "==> Fetching deterministic 40-instance stratified SWE-bench Verified slice..."
  uv run python -m app.eval.cli slice \
    --hf-dataset princeton-nlp/SWE-bench_Verified \
    --n 40 --seed 42 \
    --manifest-out "$OUT_DIR/swebench_verified_slice.json" \
    --jsonl-out "$SLICE_JSONL"
fi

if ! grep -Eq '^[[:space:]]*backend:[[:space:]]*(remote_microvm|docker_vm)' "$CONFIG_YAML"; then
  if ! docker info --format '{{json .Runtimes}}' | grep -q '"runsc"'; then
    echo "ERROR: Docker runtime 'runsc' (gVisor) not found. Refusing to fall back to runc." >&2
    echo "Use scripts/setup_linux_gvisor.sh (Linux), scripts/setup_macos_colima_gvisor.sh (macOS), or set sandbox.backend: remote_microvm." >&2
    exit 1
  fi
fi

mkdir -p "$OUT_DIR"

echo "==> Running SWE-bench slice ($SLICE_JSONL) with config ($CONFIG_YAML)..."
uv run python -m app.eval.cli run \
  --slice "$SLICE_JSONL" \
  --config "$CONFIG_YAML" \
  --out "$OUT_DIR/results.jsonl" \
  --summary-out "$OUT_DIR/SUMMARY.md" \
  --svg-out "$OUT_DIR/calibration.svg" \
  --min-precision 0.90

echo "==> Done! Generated artifacts:"
echo "  - $OUT_DIR/results.jsonl"
echo "  - $OUT_DIR/SUMMARY.md"
echo "  - $OUT_DIR/calibration.svg"
