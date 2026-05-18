#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# It must not import from method/: future approaches are evaluated by the
# same standalone code as long as they write predictions in the expected format.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"experiments": {"s3dis_segmentation": {"results": {"ezsp": {"mIoU": 76.1, ...}}}}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh ezsp                                             # evaluate with defaults
#   ./evaluate.sh ezsp --pred-dir predictions/ezsp_s3dis           # custom pred dir
#   ./evaluate.sh ezsp --dataset S3DIS --experiment s3dis_area5 --param-count-M 0.39
#   ./evaluate.sh spt --dataset S3DIS                              # compare with baseline
#
# Called from run.sh after training, or independently.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd /home/user

# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #

METHOD=""
PRED_DIR=""
DATASET="S3DIS"
SPLIT="test"
EXPERIMENT=""
TARGET_DIR=""
REFERENCE="/home/user/scoring/reference.json"
OUTPUT="/home/user/scoring/scores.json"

# --------------------------------------------------------------------------- #
# Parse remaining arguments (passthrough to evaluate.py)
# --------------------------------------------------------------------------- #

EVAL_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --pred-dir|--experiment|--dataset|--split|--target-dir|--reference|--output|--method|--s3dis-fold)
            if [[ -z "${2:-}" ]]; then
                echo "ERROR: $1 requires an argument" >&2
                exit 1
            fi
            # First positional argument is the method name
            if [[ "$1" == "--method" ]]; then
                METHOD="$2"
            elif [[ "$1" == "--pred-dir" ]]; then
                PRED_DIR="$2"
            elif [[ "$1" == "--dataset" ]]; then
                DATASET="$2"
            elif [[ "$1" == "--split" ]]; then
                SPLIT="$2"
            elif [[ "$1" == "--experiment" ]]; then
                EXPERIMENT="$2"
            elif [[ "$1" == "--target-dir" ]]; then
                TARGET_DIR="$2"
            elif [[ "$1" == "--reference" ]]; then
                REFERENCE="$2"
            elif [[ "$1" == "--output" ]]; then
                OUTPUT="$2"
            elif [[ "$1" == "--s3dis-fold" ]]; then
                EVAL_ARGS+=("$1" "$2")
            fi
            shift 2
            ;;
        -*)
            # Pass through any other flags to evaluate.py
            EVAL_ARGS+=("$1")
            if [[ -n "${2:-}" && "${2:0:1}" != "-" ]]; then
                EVAL_ARGS+=("$2")
                shift
            fi
            shift
            ;;
        *)
            # First non-flag argument is the method name.
            if [[ -z "$METHOD" ]]; then
                METHOD="$1"
            else
                EVAL_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

METHOD="${METHOD:-ezsp}"

# --------------------------------------------------------------------------- #
# Determine default prediction directory based on method name
# --------------------------------------------------------------------------- #

if [[ -z "$PRED_DIR" ]]; then
    for candidate in \
        "predictions/${METHOD}" \
        "predictions/${METHOD}_s3dis" \
        "checkpoints/${METHOD}/predictions" \
        "/home/user/logs/${METHOD}/predictions"; do
        if [[ -d "$candidate" ]]; then
            PRED_DIR="$candidate"
            break
        fi
    done
fi

if [[ -z "$PRED_DIR" ]]; then
    echo "ERROR: No prediction directory found for method '${METHOD}'." >&2
    echo "Please specify --pred-dir explicitly or ensure predictions are in:" >&2
    echo "  predictions/${METHOD}/" >&2
    echo "  predictions/${METHOD}_s3dis/" >&2
    exit 1
fi

# --------------------------------------------------------------------------- #
# Map method name to experiment automatically
# --------------------------------------------------------------------------- #

if [[ -z "$EXPERIMENT" ]]; then
    case "$METHOD" in
        ezsp|ez-sp|ez_sp)
            if [[ "$DATASET" == "S3DIS" ]]; then
                EXPERIMENT="s3dis_segmentation"
            elif [[ "$DATASET" == "DALES" ]]; then
                EXPERIMENT="dales_segmentation"
            elif [[ "$DATASET" == "KITTI-360" ]] || [[ "$DATASET" == "KITTI360" ]]; then
                EXPERIMENT="kitti360_segmentation"
            fi
            ;;
        ezsp_2level|ezsp_2l|area5_2level)
            EXPERIMENT="ablation_hierarchy"
            ;;
        ezsp_pcp|area5_pcp)
            EXPERIMENT="ablation_partition"
            ;;
        spt|superpoint_transformer)
            if [[ "$DATASET" == "S3DIS" ]]; then
                EXPERIMENT="s3dis_segmentation"
            fi
            ;;
    esac
fi

# --------------------------------------------------------------------------- #
# Build command
# --------------------------------------------------------------------------- #

EVAL_CMD=(python3 "$SCRIPT_DIR/../eval/evaluate.py")
EVAL_CMD+=(--method "$METHOD")
EVAL_CMD+=(--pred-dir "$PRED_DIR")
EVAL_CMD+=(--dataset "$DATASET")
EVAL_CMD+=(--split "$SPLIT")
EVAL_CMD+=(--reference "$REFERENCE")
EVAL_CMD+=(--output "$OUTPUT")

if [[ -n "$EXPERIMENT" ]]; then
    EVAL_CMD+=(--experiment "$EXPERIMENT")
fi
if [[ -n "$TARGET_DIR" ]]; then
    EVAL_CMD+=(--target-dir "$TARGET_DIR")
fi
EVAL_CMD+=("${EVAL_ARGS[@]}")

# --------------------------------------------------------------------------- #
# Run evaluation
# --------------------------------------------------------------------------- #

echo "=== EZ-SP Evaluation ==="
echo "Method:      $METHOD"
echo "Dataset:     $DATASET"
echo "Experiment:  ${EXPERIMENT:-auto}"
echo "Pred dir:    $PRED_DIR"
echo "Output:      $OUTPUT"
echo ""
echo "Running: ${EVAL_CMD[*]}"
echo ""

mkdir -p "$(dirname "$OUTPUT")"

"${EVAL_CMD[@]}"
