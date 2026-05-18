#!/bin/bash
# Evaluate the held-out test slice. By default this scores every method entry
# present in scoring/scores_train.json, using eval/test/ and writing
# scoring/scores_test.json.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd /home/user

METHOD=""
PRED_DIR=""
DATASET="S3DIS"
SPLIT="test"
EXPERIMENT=""
TARGET_DIR=""
REFERENCE="/home/user/scoring/reference.json"
OUTPUT="/home/user/scoring/scores_test.json"
TRAIN_SCORES="/home/user/scoring/scores_train.json"
S3DIS_FOLD=""
PARAM_COUNT_M=""
THROUGHPUT_MPTS=""
INFERENCE_TIME_S=""

EVAL_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --pred-dir|--experiment|--dataset|--split|--target-dir|--reference|--output|--method|--s3dis-fold|--param-count-M|--throughput-Mpts|--inference-time-s|--train-scores)
            if [[ -z "${2:-}" ]]; then
                echo "ERROR: $1 requires an argument" >&2
                exit 1
            fi
            case "$1" in
                --method) METHOD="$2" ;;
                --pred-dir) PRED_DIR="$2" ;;
                --dataset) DATASET="$2" ;;
                --split) SPLIT="$2" ;;
                --experiment) EXPERIMENT="$2" ;;
                --target-dir) TARGET_DIR="$2" ;;
                --reference) REFERENCE="$2" ;;
                --output) OUTPUT="$2" ;;
                --s3dis-fold) S3DIS_FOLD="$2" ;;
                --param-count-M) PARAM_COUNT_M="$2" ;;
                --throughput-Mpts) THROUGHPUT_MPTS="$2" ;;
                --inference-time-s) INFERENCE_TIME_S="$2" ;;
                --train-scores) TRAIN_SCORES="$2" ;;
            esac
            shift 2
            ;;
        -*)
            EVAL_ARGS+=("$1")
            if [[ -n "${2:-}" && "${2:0:1}" != "-" ]]; then
                EVAL_ARGS+=("$2")
                shift
            fi
            shift
            ;;
        *)
            if [[ -z "$METHOD" ]]; then
                METHOD="$1"
            else
                EVAL_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

infer_method_from_dir() {
    local path="$1"
    basename "$path" | sed -E 's/_s3dis$//'
}

find_pred_dir_for_method() {
    local method="$1"
    local candidate
    for candidate in \
        "predictions/${method}" \
        "predictions/${method}_s3dis" \
        "checkpoints/${method}/predictions" \
        "/home/user/logs/${method}/predictions"; do
        if [[ -d "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

enumerate_prediction_dirs() {
    find predictions -mindepth 1 -maxdepth 1 -type d -print 2>/dev/null | sort
    find checkpoints -mindepth 2 -maxdepth 2 -type d -path '*/predictions' -print 2>/dev/null | sort
    find logs -mindepth 2 -maxdepth 2 -type d -path '*/predictions' -print 2>/dev/null | sort
}

methods_from_train_scores() {
    python3 - "$TRAIN_SCORES" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    sys.exit(0)
with open(path) as f:
    data = json.load(f)
methods = []
seen = set()
for exp in data.get("experiments", {}).values():
    for method in exp.get("results", {}):
        if method not in seen:
            seen.add(method)
            methods.append(method)
for method in methods:
    print(method)
PY
}

pred_dir_from_train_scores() {
    local method="$1"
    python3 - "$TRAIN_SCORES" "$method" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
method = sys.argv[2]
if not path.exists():
    sys.exit(0)
with open(path) as f:
    data = json.load(f)
pred_dir = data.get("_metadata", {}).get("prediction_dirs", {}).get(method)
if pred_dir:
    print(pred_dir)
PY
}

run_one() {
    local method="$1"
    local pred_dir="$2"
    local cmd=(python3 "$SCRIPT_DIR/../eval/test/evaluate.py")
    cmd+=(--method "$method" --pred-dir "$pred_dir" --dataset "$DATASET" --split "$SPLIT")
    cmd+=(--reference "$REFERENCE" --output "$OUTPUT")
    if [[ -n "$EXPERIMENT" ]]; then
        cmd+=(--experiment "$EXPERIMENT")
    fi
    if [[ -n "$TARGET_DIR" ]]; then
        cmd+=(--target-dir "$TARGET_DIR")
    fi
    if [[ -n "$S3DIS_FOLD" ]]; then
        cmd+=(--s3dis-fold "$S3DIS_FOLD")
    fi
    if [[ -n "$PARAM_COUNT_M" ]]; then
        cmd+=(--param-count-M "$PARAM_COUNT_M")
    fi
    if [[ -n "$THROUGHPUT_MPTS" ]]; then
        cmd+=(--throughput-Mpts "$THROUGHPUT_MPTS")
    fi
    if [[ -n "$INFERENCE_TIME_S" ]]; then
        cmd+=(--inference-time-s "$INFERENCE_TIME_S")
    fi
    cmd+=("${EVAL_ARGS[@]}")

    echo "=== Test-slice evaluation ==="
    echo "Method:      $method"
    echo "Dataset:     $DATASET"
    echo "Experiment:  ${EXPERIMENT:-auto}"
    echo "Pred dir:    $pred_dir"
    echo "Output:      $OUTPUT"
    echo "Running: ${cmd[*]}"
    "${cmd[@]}"
}

mkdir -p "$(dirname "$OUTPUT")"
rm -f "$OUTPUT"

if [[ -n "$PRED_DIR" ]]; then
    METHOD="${METHOD:-$(infer_method_from_dir "$PRED_DIR")}"
    run_one "$METHOD" "$PRED_DIR"
elif [[ -n "$METHOD" ]]; then
    if ! found_dir="$(find_pred_dir_for_method "$METHOD")"; then
        echo "ERROR: No prediction directory found for method '${METHOD}'." >&2
        exit 1
    fi
    run_one "$METHOD" "$found_dir"
else
    mapfile -t methods < <(methods_from_train_scores)
    if [[ "${#methods[@]}" -gt 0 ]]; then
        for method in "${methods[@]}"; do
            found_dir="$(pred_dir_from_train_scores "$method")"
            if [[ -n "$found_dir" && ! -d "$found_dir" ]]; then
                echo "ERROR: scores_train.json maps method '${method}' to missing directory '${found_dir}'." >&2
                exit 1
            fi
            if [[ -z "$found_dir" ]] && ! found_dir="$(find_pred_dir_for_method "$method")"; then
                echo "ERROR: scores_train.json contains method '${method}', but no prediction directory was found." >&2
                exit 1
            fi
            run_one "$method" "$found_dir"
        done
    else
        mapfile -t pred_dirs < <(enumerate_prediction_dirs)
        if [[ "${#pred_dirs[@]}" -eq 0 ]]; then
            echo "ERROR: No train scores or prediction directories found to enumerate methods." >&2
            exit 1
        fi
        for dir in "${pred_dirs[@]}"; do
            run_one "$(infer_method_from_dir "$dir")" "$dir"
        done
    fi
fi
