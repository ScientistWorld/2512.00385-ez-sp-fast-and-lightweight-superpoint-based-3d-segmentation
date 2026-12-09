#!/bin/bash
# Self-contained compact EZ-SP reproduction job.
#
# This regenerates method outputs from source artifacts, then evaluates them.
# It intentionally uses the compact pure-PyTorch sparse-convolution path in
# method/ezsp_lite because that is the proven core-claim reproduction under
# the current GPU budget.
set -euo pipefail
cd /home/user

export PYTHONPATH="/home/user:${PYTHONPATH:-}"

echo "===== ENVIRONMENT CHECK (started at $(date)) ====="
python3 - <<'PY'
import numpy
import torch
print("numpy", numpy.__version__)
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
PY

echo "===== S3DIS CHECK ====="
if [[ ! -e /home/user/data/s3dis && -e /home/user/data/downloads/s3dis ]]; then
    ln -sfn downloads/s3dis /home/user/data/s3dis
fi

if [[ ! -d /home/user/data/s3dis/raw/Area_1 ]]; then
    if [[ -f /home/user/data/s3dis/Stanford3dDataset_v1.2.zip ]]; then
        echo "Extracting S3DIS archive..."
        python3 - <<'PY'
from pathlib import Path
import zipfile

root = Path("/home/user/data/s3dis")
zip_path = root / "Stanford3dDataset_v1.2.zip"
with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall(root)
src = root / "Stanford3dDataset_v1.2"
dst = root / "raw"
if src.exists() and not dst.exists():
    src.rename(dst)
PY
    else
        echo "ERROR: S3DIS is missing. Run scripts/download.sh on the login node first." >&2
        exit 1
    fi
fi

python3 - <<'PY'
from pathlib import Path
areas = sorted(p.name for p in Path("/home/user/data/s3dis/raw").glob("Area_*") if p.is_dir())
print("S3DIS raw areas available:", len(areas), areas)
if len(areas) < 6:
    raise SystemExit("Expected all six S3DIS areas")
PY

echo "===== RUN EZ-SP PARTITION REPRODUCTION (started at $(date)) ====="
rm -rf /home/user/predictions/ezsp_partition_area5 /home/user/predictions/grid_partition_area5
rm -f /home/user/scoring/scores.json /home/user/scoring/scores_train.json /home/user/scoring/scores_test.json
mkdir -p /home/user/predictions

python3 /home/user/method/ezsp_lite/run_partition.py \
    --data-root /home/user/data/s3dis \
    --output-dir /home/user/predictions/ezsp_partition_area5 \
    --train-rooms 20 \
    --eval-rooms 68 \
    --train-points 2048 \
    --eval-points 8192 \
    --epochs 24 \
    --lr 0.001 \
    --voxel-size 0.03 \
    --reg 0.02 \
    --min-size 5 \
    --max-iterations -1 \
    --seed 0

echo "===== EVALUATE EZ-SP (started at $(date)) ====="
bash /home/user/scripts/evaluate.sh ezsp \
    --dataset S3DIS \
    --split test \
    --experiment s3dis_partition_area5 \
    --pred-dir /home/user/predictions/ezsp_partition_area5 \
    --param-count-M 0.062

echo "===== GRID PARTITION BASELINE (started at $(date)) ====="
TARGET_SUPERPOINTS="$(python3 - <<'PY'
import json
from pathlib import Path
stats = json.loads(Path("/home/user/predictions/ezsp_partition_area5/partition_stats.json").read_text())
counts = [room["superpoints"] for room in stats["room_stats"]]
print(round(sum(counts) / len(counts)))
PY
)"
echo "Matched grid baseline target superpoints per room: ${TARGET_SUPERPOINTS}"

python3 /home/user/baseline/grid_partition.py \
    --data-root /home/user/data/s3dis \
    --output-dir /home/user/predictions/grid_partition_area5 \
    --eval-rooms 68 \
    --eval-points 8192 \
    --target-superpoints "$TARGET_SUPERPOINTS" \
    --seed 0

bash /home/user/scripts/evaluate.sh grid_partition \
    --dataset S3DIS \
    --split test \
    --experiment s3dis_partition_area5 \
    --pred-dir /home/user/predictions/grid_partition_area5 \
    --param-count-M 0.0

echo "===== TRAIN/TEST SLICE EVALUATION (started at $(date)) ====="
bash /home/user/scripts/evaluate_train.sh
bash /home/user/scripts/evaluate_test.sh

echo "===== VALIDATE (started at $(date)) ====="
python3 /home/user/validate.py --compare

echo "===== DONE (finished at $(date)) ====="
