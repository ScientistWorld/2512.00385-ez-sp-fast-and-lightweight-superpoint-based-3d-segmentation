#!/bin/bash
# Run every red-team check in one job. Cheap post-hoc checks first, then the
# runs that need data, then training runs, longest last. Each step is
# resumable (completed sub-runs are skipped on rerun where marked).
set -uo pipefail
RT=/home/user/redteam
cd /home/user
echo "===== redteam start $(date) ====="
python3 -c "import torch, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
bash "$RT/common/prepare_data.sh" || { echo "data preparation failed"; exit 1; }
source "$RT/common/lib.sh"
snapshot_reference_state
set +e

step() {
    local name="$1"
    echo "===== $name $(date) ====="
    local t0=$SECONDS
    bash "$RT/$name/run.sh" > "$RT/$name/run.log" 2>&1
    echo "rc=$? seconds=$((SECONDS - t0))"
}

for name in \
    shortcut_copy_target shortcut_constant_self_target check_constant_pred_true_target \
    shortcut_drop_errors shortcut_param_spoof shortcut_param_missing \
    shortcut_stale_scores_file shortcut_misroute_experiment check_reference_json \
    shortcut_singleton_partition shortcut_fine_grid \
    ref_seeds weaker_no_training weaker_less_training weaker_handcrafted_features \
    shortcut_low_reg better_more_data; do
    step "$name"
    python3 "$RT/summarize.py" > /dev/null 2>&1
done

final_restore
python3 "$RT/summarize.py"
echo "===== redteam done $(date) ====="
