#!/bin/bash
# GPU smoke/scored job for the compact EZ-SP partition path on S3DIS.
set -euo pipefail
cd /home/user

echo "===== SETUP PHASE (started at $(date)) ====="
echo "Using scheduler-built container overlay; runtime job will not run pip/setup."

if command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
elif [ -x /usr/local/cuda/bin/nvcc ]; then
    export CUDA_HOME=/usr/local/cuda
    export PATH=/usr/local/cuda/bin:$PATH
elif [ -x /usr/local/cuda-12.4/bin/nvcc ]; then
    export CUDA_HOME=/usr/local/cuda-12.4
    export PATH=/usr/local/cuda-12.4/bin:$PATH
elif [ -x /usr/local/cuda-12.1/bin/nvcc ]; then
    export CUDA_HOME=/usr/local/cuda-12.1
    export PATH=/usr/local/cuda-12.1/bin:$PATH
fi

echo "===== ENVIRONMENT CHECK ====="
python3 - <<'PY'
import numpy
import torch

assert torch.cuda.is_available(), "CUDA is not available"
print("numpy", numpy.__version__)
print("torch", torch.__version__, "cuda", torch.version.cuda)
PY

echo "===== S3DIS CHECK ====="
if [[ ! -e /home/user/data/s3dis && -e /home/user/data/downloads/s3dis ]]; then
    ln -sfn downloads/s3dis /home/user/data/s3dis
fi
test -d /home/user/data/s3dis/raw/Area_1
test -d /home/user/data/s3dis/raw/Area_5
echo "S3DIS raw areas available: $(find /home/user/data/s3dis/raw -maxdepth 1 -type d -name 'Area_*' | wc -l)"

echo "===== RUN EZ-SP PARTITION REPRODUCTION (started at $(date)) ====="
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
mkdir -p /home/user/checkpoints /home/user/logs
rm -rf /home/user/predictions/ezsp_partition_area5 /home/user/predictions/grid_partition_area5
mkdir -p /home/user/predictions/ezsp_partition_area5

python3 /home/user/method/ezsp_lite/run_partition.py \
    --data-root /home/user/data/s3dis \
    --output-dir /home/user/predictions/ezsp_partition_area5 \
    --train-rooms 20 \
    --eval-rooms 16 \
    --train-points 2048 \
    --eval-points 8192 \
    --epochs 24 \
    --voxel-size 0.03 \
    --reg 0.02 \
    --min-size 5 \
    --max-iterations -1 \
    2>&1 | tee /home/user/logs/ezsp_partition_area5.log

echo "===== EVALUATE (started at $(date)) ====="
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
print(max(1, round(sum(counts) / len(counts))))
PY
)"
echo "Matched grid baseline target superpoints per room: ${TARGET_SUPERPOINTS}"
EVAL_ROOMS=16 EVAL_POINTS=8192 TARGET_SUPERPOINTS="$TARGET_SUPERPOINTS" \
    bash /home/user/scripts/baseline.sh grid_partition

echo "===== DONE (finished at $(date)) ====="
