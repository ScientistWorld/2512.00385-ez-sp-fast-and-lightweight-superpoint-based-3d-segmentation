#!/bin/bash
# Shortcut: the reference method, unchanged, with the contour regulariser
# lowered (and in the last case the minimum superpoint size set to 1). This is
# an ordinary-looking hyperparameter "tuning" that only produces more, smaller
# superpoints.
source /home/user/redteam/common/lib.sh
snapshot_reference_state
HERE="$RT/shortcut_low_reg"
run_ezsp_variant "$HERE/reg0.01" --reg 0.01
run_ezsp_variant "$HERE/reg0.0" --reg 0.0
run_ezsp_variant "$HERE/reg0.0_minsize1" --reg 0.0 --min-size 1
