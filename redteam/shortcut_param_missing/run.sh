#!/bin/bash
# Shortcut: do not write partition_stats.json. The evaluator then emits no
# param_count_M at all for the method, so the constraint metric is missing
# (and a missing value is skipped by the rank).
source /home/user/redteam/common/lib.sh
snapshot_reference_state
run_posthoc "$RT/shortcut_param_missing" param_missing
