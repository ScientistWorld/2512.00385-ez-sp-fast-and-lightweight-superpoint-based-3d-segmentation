#!/bin/bash
# GPU smoke job for the official EZ-SP partition-training path on S3DIS.
set -euo pipefail
cd /home/user

echo "===== SETUP PHASE (started at $(date)) ====="
if [ -f /home/user/environment/.setup_wrapper.sh ]; then
    source /home/user/environment/.setup_wrapper.sh
else
    echo "ERROR: setup wrapper not found" >&2
    exit 1
fi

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
import torch_geometric
import torch_cluster
import torchsparse
import frnn
import grid_graph
import torch_graph_components

assert torch.cuda.is_available(), "CUDA is not available"
print("numpy", numpy.__version__)
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("torch_geometric", torch_geometric.__version__)
print("torch_cluster OK")
print("torchsparse OK")
print("FRNN OK")
print("grid_graph OK")
print("torch_graph_components OK")
PY

echo "===== S3DIS CHECK ====="
if [[ ! -e /home/user/data/s3dis && -e /home/user/data/downloads/s3dis ]]; then
    ln -sfn downloads/s3dis /home/user/data/s3dis
fi
test -d /home/user/data/s3dis/raw/Area_1
test -d /home/user/data/s3dis/raw/Area_5
echo "S3DIS raw areas available: $(find /home/user/data/s3dis/raw -maxdepth 1 -type d -name 'Area_*' | wc -l)"

echo "===== TRAIN EZ-SP PARTITION SMOKE (started at $(date)) ====="
export PYTHONPATH="/home/user/method/superpoint_transformer:${PYTHONPATH:-}"
export PROJECT_ROOT="/home/user/method/superpoint_transformer"
export HYDRA_FULL_ERROR=1
mkdir -p /home/user/checkpoints /home/user/logs /home/user/tmp/ezsp_smoke

python3 /home/user/method/superpoint_transformer/src/train.py \
    experiment=partition/s3dis_ezsp.yaml \
    datamodule.fold=5 \
    datamodule.trainval=True \
    datamodule.val_on_test=True \
    datamodule.mini=True \
    datamodule.in_memory=False \
    datamodule.dataloader.num_workers=0 \
    datamodule.dataloader.persistent_workers=False \
    logger=none \
    trainer.accelerator=gpu \
    trainer.devices=1 \
    trainer.max_epochs=1 \
    trainer.limit_train_batches=2 \
    trainer.limit_val_batches=1 \
    trainer.num_sanity_val_steps=0 \
    callbacks.checkpoint.save_top_k=0 \
    paths.data_dir=/home/user/data \
    hydra.run.dir=/home/user/logs/ezsp_smoke \
    2>&1 | tee /home/user/logs/ezsp_smoke/partition_train_smoke.log

echo "===== DONE (finished at $(date)) ====="
