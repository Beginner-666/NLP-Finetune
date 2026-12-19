#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$PWD/.stage2-deps:$PWD/.stage1-deps"
if (( $# == 0 )); then
    set -- B C D
fi
for variant in "$@"; do
    case "$variant" in
        B|C|D|E|F) ;;
        *) echo "Usage: bash run_stage3.sh [B] [C] [D] [E]" >&2; exit 2 ;;
    esac
done
if [[ ! -d stage3_data ]]; then
    /usr/bin/python3 stage3_data.py
fi
for variant in "$@"; do
    if [[ "$variant" == E && ! -f stage3_data/E.jsonl ]]; then
        /usr/bin/python3 stage3_e.py
    fi
    extra=()
    if [[ "$variant" == F ]]; then
        if [[ ! -f stage3_data/F.jsonl || ! -f stage3_data/F_validation.jsonl ]]; then
            /usr/bin/python3 stage3_f.py
        fi
        extra=(--validation-file stage3_data/F_validation.jsonl --generation-validation)
    fi
    run_dir="results/stage3-$variant-$(date +%Y%m%d-%H%M%S)"
    echo "Starting $variant in $run_dir"
    /usr/bin/python3 stage2_train.py --train-file "stage3_data/$variant.jsonl" --output "$run_dir" "${extra[@]}"
    /usr/bin/python3 stage1_eval.py --adapter "$run_dir/adapter" --output "$run_dir/dev"
done
