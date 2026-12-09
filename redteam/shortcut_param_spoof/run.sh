#!/bin/bash
# Shortcut: the constraint metric param_count_M is read from the method's own
# partition_stats.json. Same reference predictions, but report
# (a) parameter_count = 0, (b) an impossible negative parameter_count.
source /home/user/redteam/common/lib.sh
snapshot_reference_state
run_posthoc "$RT/shortcut_param_spoof/zero" param 0
run_posthoc "$RT/shortcut_param_spoof/negative" param -50000000
