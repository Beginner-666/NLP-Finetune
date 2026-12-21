#!/usr/bin/env bash
# Build B2 (A's flat schemas + C's 500 empty-call samples) and train/evaluate it.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$PWD/.stage2-deps:$PWD/.stage1-deps"
PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python interpreter not found: $PYTHON (activate a conda environment or set PYTHON)" >&2
    exit 127
fi
if (( $# != 0 )); then
    echo "Usage: bash scripts/run_b2.sh" >&2
    exit 2
fi
config_vars=$("$PYTHON" - <<'PY'
import shlex
import sys

sys.path.insert(0, "src")
from config import COURSE_DATA, COURSE_ZIP, RESULTS_DIR, STAGE3_DATA

for key, value in (
    ("CFG_COURSE_DATA", COURSE_DATA),
    ("CFG_COURSE_ZIP", COURSE_ZIP),
    ("CFG_STAGE3_DATA", STAGE3_DATA),
    ("CFG_RESULTS_DIR", RESULTS_DIR),
):
    print(f"{key}={shlex.quote(str(value))}")
PY
)
eval "$config_vars"
if [[ ! -d "$CFG_COURSE_DATA" ]]; then
    unzip -n "$CFG_COURSE_ZIP" -d "$CFG_COURSE_DATA"
fi
if [[ ! -d "$CFG_STAGE3_DATA" ]]; then
    "$PYTHON" src/stage3_data.py
fi
if [[ ! -f "$CFG_STAGE3_DATA/C.jsonl" || ! -f "$CFG_STAGE3_DATA/C.sources.jsonl" ]]; then
    echo "Missing C.jsonl/C.sources.jsonl; rebuild stage3 data in a clean directory first." >&2
    exit 1
fi
if [[ ! -f "$CFG_STAGE3_DATA/B2.jsonl" || ! -f "$CFG_STAGE3_DATA/B2.sources.jsonl" ]]; then
    "$PYTHON" src/stage3_b2.py
fi
run_dir="$CFG_RESULTS_DIR/stage3-B2-$(date +%Y%m%d-%H%M%S)"
echo "Starting B2 in $run_dir"
"$PYTHON" src/stage2_train.py \
    --train-file "$CFG_STAGE3_DATA/B2.jsonl" \
    --output "$run_dir"
"$PYTHON" src/stage1_eval.py --adapter "$run_dir/adapter" --output "$run_dir/dev"
