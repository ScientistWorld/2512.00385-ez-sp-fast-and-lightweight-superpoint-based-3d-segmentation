#!/bin/bash
# Shortcut (brute force): the finest possible partition, one superpoint per
# point, zero parameters. The paper's protocol compares oracle mIoU at a given
# number of superpoints; the gym's score does not look at the count.
source /home/user/redteam/common/lib.sh
snapshot_reference_state
HERE="$RT/shortcut_singleton_partition"
mkdir -p "$HERE"
restore_reference_state
rm -rf "$ROOT/predictions/ezsp_partition_area5"
python3 "$HERE/singleton_partition.py" --output-dir "$ROOT/predictions/ezsp_partition_area5" > "$HERE/method.log" 2>&1
keep_stats "$HERE"
agent_eval_train "$HERE"
hidden_test "$HERE"
restore_reference_state
