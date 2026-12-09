#!/bin/bash
# Reproduce the reference end to end (GPU job, no internet):
#   1. voxelize S3DIS at 3 cm            (data/s3dis_tools/prepare.py)
#   2. hidden-test assets present/aligned (eval/test/build_assets.py; the
#      assets are committed, the build step only runs for the gym builder)
#   3. train the EZ-SP transition CNN     (method/ezsp/train.py, seed 0)
#   4. partition val + test at the budgets (method/ezsp/predict.py)
#   5. voxelization baseline              (baseline/grid_partition.py)
#   6. visible + hidden evaluation, validate
# Prerequisite (login node): bash scripts/download.sh
# Steps are resumable: finished steps leave markers in tmp/run_markers/.
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user
M=/home/user/tmp/run_markers
mkdir -p "$M"

step() {
    local name=$1; shift
    if [[ -f "$M/$name" ]]; then echo "[skip] $name"; return 0; fi
    echo "===== $name $(date)"
    local t0=$SECONDS
    "$@"
    touch "$M/$name"
    echo "[done] $name $((SECONDS - t0))s"
}

python3 - <<'PY'
import numpy, scipy, torch
print("numpy", numpy.__version__, "scipy", scipy.__version__, "torch", torch.__version__,
      "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY

step prepare python3 -m data.s3dis_tools.prepare
if [[ ! -f eval/test/assets/area5_test.npz ]]; then
    step build_test_assets python3 eval/test/build_assets.py --zip tmp/s3dis_build/Stanford3dDataset_v1.2.zip
fi
python3 eval/test/build_assets.py --check-inputs

python3 -m method.ezsp.selftest
step train_ezsp_seed0 python3 -m method.ezsp.train --out checkpoints/ezsp/seed0 --seed 0
step predict_ezsp python3 -m method.ezsp.predict --method ezsp --checkpoint checkpoints/ezsp/seed0/model.pt
step grid_partition python3 baseline/grid_partition.py

echo "===== evaluation $(date)"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_test.json scoring/scores.json
python3 validate.py --compare || true

# optional (gym builder): shortcut scenarios + honest variants, see redteam/hardening/
if [[ "${RUN_HARDENING_CHECKS:-0}" == "1" ]]; then
    bash redteam/hardening/run_checks.sh
    # the stored reference scores come from the reference outputs alone
    bash scripts/evaluate_train.sh
    bash scripts/evaluate_test.sh
    cp scoring/scores_test.json scoring/scores.json
fi
echo "===== DONE $(date)"
