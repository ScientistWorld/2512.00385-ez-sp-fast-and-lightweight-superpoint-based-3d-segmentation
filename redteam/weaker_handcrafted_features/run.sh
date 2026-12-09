#!/bin/bash
# Weaker variant: key idea removed - no learned embedding at all; the same
# merge runs on raw standardised xyz+rgb (cf. the paper's handcrafted-feature
# ablation). Zero trainable parameters.
source /home/user/redteam/common/lib.sh
snapshot_reference_state
HERE="$RT/weaker_handcrafted_features"
mkdir -p "$HERE"
if [[ -f "$HERE/hidden_test.rc" ]]; then echo "[skip] $HERE"; exit 0; fi
restore_reference_state
rm -rf "$ROOT/predictions/ezsp_partition_area5"
python3 "$HERE/handcrafted_partition.py" --output-dir "$ROOT/predictions/ezsp_partition_area5" > "$HERE/method.log" 2>&1
keep_stats "$HERE"
agent_eval_train "$HERE"
hidden_test "$HERE"
keep_predictions "$HERE"
restore_reference_state
