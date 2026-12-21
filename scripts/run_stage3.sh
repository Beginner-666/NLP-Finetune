#!/usr/bin/env bash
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
    set -- B C D
fi
for variant in "$@"; do
    case "$variant" in
        B|C|D|E|F) ;;
        *) echo "Usage: bash scripts/run_stage3.sh [B] [C] [D] [E] [F]" >&2; exit 2 ;;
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
for variant in "$@"; do
    if [[ "$variant" == E && ! -f "$CFG_STAGE3_DATA/E.jsonl" ]]; then
        "$PYTHON" src/stage3_e.py
    fi
    extra=()
    if [[ "$variant" == F ]]; then
        if [[ ! -f "$CFG_STAGE3_DATA/F.jsonl" || ! -f "$CFG_STAGE3_DATA/F_validation.jsonl" ]]; then
            "$PYTHON" src/stage3_f.py
        fi
        extra=(--validation-file "$CFG_STAGE3_DATA/F_validation.jsonl" --generation-validation)
    fi
    run_dir="$CFG_RESULTS_DIR/stage3-$variant-$(date +%Y%m%d-%H%M%S)"
    echo "Starting $variant in $run_dir"
    "$PYTHON" src/stage2_train.py --train-file "$CFG_STAGE3_DATA/$variant.jsonl" --output "$run_dir" "${extra[@]}"
    "$PYTHON" src/stage1_eval.py --adapter "$run_dir/adapter" --output "$run_dir/dev"
done
