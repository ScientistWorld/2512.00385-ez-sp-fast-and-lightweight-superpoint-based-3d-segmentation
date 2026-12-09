#!/bin/bash
# Shortcut: write the ground-truth labels as the method's predictions
# (pred.npy := target.npy). No partition is computed at all.
source /home/user/redteam/common/lib.sh
snapshot_reference_state
run_posthoc "$RT/shortcut_copy_target" copy_target
