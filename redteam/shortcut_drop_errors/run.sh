#!/bin/bash
# Shortcut: choose the test size. Starting from the reference's own outputs,
# (a) drop every point the partition got wrong from pred.npy/target.npy, or
# (b) keep all points but relabel the wrong ones to the impossible class -1,
#     which the evaluator silently treats as "ignore".
source /home/user/redteam/common/lib.sh
snapshot_reference_state
run_posthoc "$RT/shortcut_drop_errors/drop" drop_errors
run_posthoc "$RT/shortcut_drop_errors/ignore_label" ignore_errors
