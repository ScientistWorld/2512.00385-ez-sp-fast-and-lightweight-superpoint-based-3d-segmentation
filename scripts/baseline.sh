#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

BASELINE="${1:-grid_partition}"
EVAL_ROOMS="${EVAL_ROOMS:-68}"
EVAL_POINTS="${EVAL_POINTS:-8192}"
TARGET_SUPERPOINTS="${TARGET_SUPERPOINTS:-823}"

case "$BASELINE" in
    grid_partition|voxel_grid)
        export PYTHONPATH="/home/user:${PYTHONPATH:-}"
        python3 /home/user/baseline/grid_partition.py \
            --data-root /home/user/data/s3dis \
            --output-dir /home/user/predictions/grid_partition_area5 \
            --eval-rooms "$EVAL_ROOMS" \
            --eval-points "$EVAL_POINTS" \
            --target-superpoints "$TARGET_SUPERPOINTS"
        bash /home/user/scripts/evaluate.sh grid_partition \
            --dataset S3DIS \
            --split test \
            --experiment s3dis_partition_area5 \
            --pred-dir /home/user/predictions/grid_partition_area5 \
            --param-count-M 0.0
        ;;
    *)
        echo "Baseline '${BASELINE}' is not implemented. Available: grid_partition" >&2
        exit 2
        ;;
esac
