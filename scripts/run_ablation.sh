#!/usr/bin/env bash
# Retrain C/D/F from scratch with the self-built validation set and generation-based selection.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$PWD/.stage2-deps:$PWD/.stage1-deps"
PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python interpreter not found: $PYTHON (activate a conda environment or set PYTHON)" >&2
    exit 127
fi
if (( $# == 0 )); then
    set -- C D
fi
for variant in "$@"; do
    case "$variant" in
        C|D|F) ;;
        *) echo "Usage: bash scripts/run_ablation.sh [C] [D] [F]" >&2; exit 2 ;;
    esac
done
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
validation_file="$CFG_STAGE3_DATA/F_validation.jsonl"
if [[ ! -f "$validation_file" ]]; then
    if [[ ! -f "$CFG_STAGE3_DATA/D.jsonl" ]]; then
        echo "Missing $CFG_STAGE3_DATA/D.jsonl; rebuild stage3 data in a clean directory first." >&2
        exit 1
    fi
    "$PYTHON" src/stage3_f.py
fi
for variant in "$@"; do
    train_file="$CFG_STAGE3_DATA/$variant.jsonl"
    if [[ ! -f "$train_file" ]]; then
        echo "Missing $train_file; rebuild stage3 data in a clean directory first." >&2
        exit 1
    fi
    run_dir="$CFG_RESULTS_DIR/ablation-$variant-selfval-$(date +%Y%m%d-%H%M%S)"
    echo "Starting self-validation ablation $variant in $run_dir"
    "$PYTHON" src/stage2_train.py \
        --train-file "$train_file" \
        --validation-file "$validation_file" \
        --generation-validation \
        --save-total-limit 3 \
        --output "$run_dir"
    "$PYTHON" src/stage1_eval.py --adapter "$run_dir/adapter" --output "$run_dir/dev"
done
