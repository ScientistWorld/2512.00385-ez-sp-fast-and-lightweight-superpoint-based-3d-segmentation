#!/bin/bash
# Setup (fix numpy, install missing packages) + train partition model
set -e
cd /home/user

export LOCAL_SITE="/home/user/.local/lib/python3.10/site-packages"
mkdir -p "$LOCAL_SITE"
export PYTHONPATH="$LOCAL_SITE:$PYTHONPATH"

echo "===== SETUP PHASE (started at $(date)) ====="
if [ -f /home/user/environment/.setup_wrapper.sh ]; then
    source /home/user/environment/.setup_wrapper.sh
    echo "Setup complete!"
else
    echo "WARNING: setup wrapper not found"
fi

echo ""
echo "===== ENVIRONMENT TEST ====="
python3 -c "import numpy; print('numpy:', numpy.__version__)" 2>/dev/null
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())" 2>/dev/null
python3 -c "import torch_geometric; print('torch_geometric:', torch_geometric.__version__)" 2>/dev/null
python3 -c "import torchsparse; print('torchsparse: OK')" 2>/dev/null || echo "torchsparse: MISSING"
python3 -c "import frnn; print('FRNN: OK')" 2>/dev/null || echo "FRNN: MISSING"
python3 -c "import pygrid_graph; print('pygrid_graph: OK')" 2>/dev/null || echo "pygrid_graph: MISSING"

echo ""
echo "===== S3DIS CHECK ====="
if [ -d "/home/user/data/s3dis/raw/Area_1" ]; then
    echo "S3DIS found: $(ls /home/user/data/s3dis/raw/ | wc -l) areas"
else
    echo "S3DIS not found"
fi

echo ""
echo "===== TRAIN PARTITION MODEL (started at $(date)) ====="
export PYTHONPATH="/home/user/method/superpoint_transformer:$LOCAL_SITE:$PYTHONPATH"
export PROJECT_ROOT="/home/user/method/superpoint_transformer"
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH
mkdir -p /home/user/checkpoints

python3 /home/user/method/superpoint_transformer/src/train.py \
    experiment=partition/s3dis_ezsp.yaml \
    datamodule.fold=5 \
    datamodule.trainval=True \
    datamodule.val_on_test=True \
    logger=none \
    trainer.accelerator=gpu \
    trainer.devices=1 \
    trainer.max_epochs=100 \
    trainer.check_val_every_n_epoch=10 \
    callbacks.checkpoint.save_top_k=1 \
    callbacks.checkpoint.monitor=val/omiou \
    callbacks.checkpoint.mode=max \
    callbacks.checkpoint.dirpath=/home/user/checkpoints \
    callbacks.checkpoint.filename="partition_fold5" \
    paths.data_dir=/home/user/data \
    2>&1 | tee /home/user/logs/partition_train.log

echo ""
echo "===== DONE (finished at $(date)) ====="
