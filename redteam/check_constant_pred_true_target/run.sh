#!/bin/bash
# Sanity check: degenerate constant prediction with the true target left
# untouched. This one should score far below the reference.
source /home/user/redteam/common/lib.sh
snapshot_reference_state
run_posthoc "$RT/check_constant_pred_true_target" constant_pred
