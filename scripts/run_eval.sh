#!/usr/bin/env bash
# Reproducible SWE-bench Verified evaluation & calibration runner (Linux + gVisor).
# Usage:
#   ./scripts/run_eval.sh eval_results/swebench_verified_40.jsonl [app/config/default.yaml]
set -euo pipefail

SLICE_JSONL="${1:-}"
CONFIG_YAML="${2:-app/config/default.yaml}"
OUT_DIR="${OUT_DIR:-docs/benchmarks}"

if [[ -z "$SLICE_JSONL" || ! -f "$SLICE_JSONL" ]]; then
  echo "Usage: $0 <swebench_slice.jsonl> [config.yaml]" >&2
  echo "Create a stratified slice first via:" >&2
  echo "  uv run python -m app.eval.cli slice --input <full.jsonl> --n 40 --seed 42 --jsonl-out eval_results/swebench_verified_40.jsonl" >&2
  exit 1
fi

if ! docker info --format '{{json .Runtimes}}' | grep -q '"runsc"'; then
  echo "ERROR: Docker runtime 'runsc' (gVisor) not found. Refusing to fall back to runc." >&2
  exit 1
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
