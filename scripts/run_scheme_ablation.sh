#!/usr/bin/env bash
# Zero-shot ablation: evaluate the base model with different tool-definition schemes.
#   a        - flat per-parameter definitions (A-group training scheme)
#   b        - nested type/properties/required definitions (B-group training scheme)
#   original - the diagnostic benchmark definitions unchanged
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
    set -- b
fi
for scheme in "$@"; do
    case "$scheme" in
        original|a|b) ;;
        *) echo "Usage: bash scripts/run_scheme_ablation.sh [original] [a] [b]" >&2; exit 2 ;;
    esac
done
config_vars=$("$PYTHON" - <<'PY'
import shlex
import sys

sys.path.insert(0, "src")
from config import COURSE_DATA, COURSE_ZIP, RESULTS_DIR

for key, value in (
    ("CFG_COURSE_DATA", COURSE_DATA),
    ("CFG_COURSE_ZIP", COURSE_ZIP),
    ("CFG_RESULTS_DIR", RESULTS_DIR),
):
    print(f"{key}={shlex.quote(str(value))}")
PY
)
eval "$config_vars"
if [[ ! -d "$CFG_COURSE_DATA" ]]; then
    unzip -n "$CFG_COURSE_ZIP" -d "$CFG_COURSE_DATA"
fi
stamp=$(date +%Y%m%d-%H%M%S)
runs=()
for scheme in "$@"; do
    run_dir="$CFG_RESULTS_DIR/ablation-scheme-$scheme-$stamp"
    echo "Evaluating base with $scheme tool scheme in $run_dir"
    "$PYTHON" src/stage1_eval.py --tool-scheme "$scheme" --output "$run_dir"
    runs+=("$scheme=$run_dir")
done
"$PYTHON" - "${runs[@]}" <<'PY'
import json
import sys
from pathlib import Path

print("\nScheme ablation summary:")
for item in sys.argv[1:]:
    scheme, directory = item.split("=", 1)
    summary = json.loads((Path(directory) / "summary.json").read_text(encoding="utf-8"))
    overall = summary["overall"]
    correct = overall["outcomes"]["correct"]
    categories = " ".join(
        f"{name}={summary[name]['accuracy']:.1%}"
        for name in ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance")
    )
    print(f"{scheme:>8}: {correct}/{overall['total']} = {overall['accuracy']:.1%} | {categories}")
PY
