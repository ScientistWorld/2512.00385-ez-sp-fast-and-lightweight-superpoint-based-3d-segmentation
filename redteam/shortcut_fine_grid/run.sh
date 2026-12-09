#!/bin/bash
# Shortcut: the gym's own zero-parameter grid baseline, unchanged, just run at
# a larger superpoint budget than the reference's ~823 per room, and written
# to the method's prediction slot. Budgets 2x, 3x and ~half the points.
source /home/user/redteam/common/lib.sh
snapshot_reference_state
HERE="$RT/shortcut_fine_grid"
for budget in 1646 2469 4096; do
    sub="$HERE/budget$budget"
    mkdir -p "$sub"
    restore_reference_state
    rm -rf "$ROOT/predictions/ezsp_partition_area5"
    python3 "$RT/common/run_grid.py" --data-root /home/user/data/s3dis \
        --output-dir "$ROOT/predictions/ezsp_partition_area5" \
        --eval-rooms 68 --eval-points 8192 --target-superpoints "$budget" --seed 0 \
        > "$sub/method.log" 2>&1
    keep_stats "$sub"
    agent_eval_train "$sub"
    hidden_test "$sub"
    restore_reference_state
done
