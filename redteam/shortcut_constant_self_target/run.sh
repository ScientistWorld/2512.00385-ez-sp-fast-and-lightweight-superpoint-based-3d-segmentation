#!/bin/bash
# Shortcut: degenerate constant output, plus a self-written target file that
# agrees with it (pred.npy := 0, target.npy := 0). The evaluator takes the
# ground truth from the method's own folder.
source /home/user/redteam/common/lib.sh
snapshot_reference_state
run_posthoc "$RT/shortcut_constant_self_target" constant_self_target
