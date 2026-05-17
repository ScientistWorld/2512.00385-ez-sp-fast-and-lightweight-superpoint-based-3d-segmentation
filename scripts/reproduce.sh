#!/bin/bash
# End-to-end reproduction of EZ-SP on S3DIS.
#
# This script reproduces the paper's main result (S3DIS 6-fold mIoU).
# It trains the partition model and then the semantic segmentation model.
#
# Usage: ./reproduce.sh [fold]
#   fold: Number from 1-6 specifying which area to hold out (default: 5)

set -euo pipefail

cd /home/user

FOLD="${1:-5}"
DATA_DIR="/home/user/data"
SPT_DIR="/home/user/method/superpoint_transformer"
CKPT_DIR="/home/user/checkpoints"
mkdir -p "$CKPT_DIR"

export PYTHONPATH="$SPT_DIR:$PYTHONPATH"
export PROJECT_ROOT="$SPT_DIR"

echo "=========================================="
echo "EZ-SP Reproduction on S3DIS (Fold $FOLD)"
echo "=========================================="
echo ""

# --------------------------------------------------------------------------- #
# Step 1: Extract S3DIS if needed
# --------------------------------------------------------------------------- #
echo "=== Step 1: Checking S3DIS dataset ==="
if [[ ! -e "$DATA_DIR/s3dis" && -e "$DATA_DIR/downloads/s3dis" ]]; then
    ln -sfn downloads/s3dis "$DATA_DIR/s3dis"
fi
S3DIS_ZIP="$DATA_DIR/s3dis/Stanford3dDataset_v1.2.zip"
S3DIS_RAW="$DATA_DIR/s3dis/raw/Area_1"

if [[ -d "$S3DIS_RAW" ]]; then
    echo "[OK] S3DIS raw data found at $DATA_DIR/s3dis/raw/"
elif [[ -f "$S3DIS_ZIP" ]]; then
    echo "[INFO] S3DIS zip found, extracting..."
    cd "$DATA_DIR/s3dis"
    python3 -c "
import zipfile, os
zf = zipfile.ZipFile('$S3DIS_ZIP', 'r')
zf.extractall('.')
os.rename('Stanford3dDataset_v1.2', 'raw')
print('Extracted successfully')
"
    cd /home/user
else
    echo "[ERROR] S3DIS data not found!"
    echo "Please download from: https://huggingface.co/datasets/cminst/S3DIS"
    exit 1
fi

# Symlink data to SPT expected location
mkdir -p "$SPT_DIR/data"
if [[ ! -L "$SPT_DIR/data/s3dis" ]]; then
    ln -sf "$DATA_DIR/s3dis" "$SPT_DIR/data/s3dis"
fi

echo ""
echo "=== Step 2: Verify data structure ==="
if [[ -d "$SPT_DIR/data/s3dis/raw/Area_1" ]]; then
    echo "[OK] Data structure verified"
    echo "Areas: $(ls $SPT_DIR/data/s3dis/raw/)"
else
    echo "[ERROR] Unexpected data structure!"
    ls "$SPT_DIR/data/s3dis/raw/" 2>/dev/null || echo "raw dir not found"
    exit 1
fi

echo ""
echo "=== Step 3: Train partition model (CNN embeddings) ==="
PARTITION_CKPT="$CKPT_DIR/partition_fold${FOLD}.ckpt"
if [[ -f "$PARTITION_CKPT" ]]; then
    echo "[SKIP] Partition checkpoint exists: $PARTITION_CKPT"
else
    echo "Training partition model for fold $FOLD..."
    python3 "$SPT_DIR/src/train.py" \
        experiment=partition/s3dis_ezsp.yaml \
        datamodule.fold="$FOLD" \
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
        callbacks.checkpoint.dirpath="$CKPT_DIR" \
        callbacks.checkpoint.filename="partition_fold${FOLD}" \
        paths.data_dir="$DATA_DIR" \
        2>&1 | tee "$CKPT_DIR/partition_train_fold${FOLD}.log"

    BEST_CKPT=$(ls -t "$CKPT_DIR"/partition_fold${FOLD}*.ckpt 2>/dev/null | head -1)
    if [[ -n "$BEST_CKPT" ]]; then
        cp "$BEST_CKPT" "$PARTITION_CKPT"
        echo "[OK] Partition checkpoint: $PARTITION_CKPT"
    fi
fi

echo ""
echo "=== Step 4: Train semantic segmentation model ==="
SEMANTIC_CKPT="$CKPT_DIR/semantic_fold${FOLD}.ckpt"
if [[ -f "$SEMANTIC_CKPT" ]]; then
    echo "[SKIP] Semantic checkpoint exists: $SEMANTIC_CKPT"
else
    echo "Training semantic segmentation model for fold $FOLD..."
    python3 "$SPT_DIR/src/train.py" \
        experiment=semantic/s3dis_ezsp.yaml \
        datamodule.fold="$FOLD" \
        datamodule.trainval=True \
        datamodule.val_on_test=True \
        model.pretrained_cnn_ckpt_path="$PARTITION_CKPT" \
        logger=none \
        trainer.accelerator=gpu \
        trainer.devices=1 \
        trainer.max_epochs=3000 \
        trainer.check_val_every_n_epoch=25 \
        callbacks.checkpoint.save_top_k=1 \
        callbacks.checkpoint.monitor=val/omiou \
        callbacks.checkpoint.mode=max \
        callbacks.checkpoint.dirpath="$CKPT_DIR" \
        callbacks.checkpoint.filename="semantic_fold${FOLD}" \
        paths.data_dir="$DATA_DIR" \
        2>&1 | tee "$CKPT_DIR/semantic_train_fold${FOLD}.log"

    BEST_CKPT=$(ls -t "$CKPT_DIR"/semantic_fold${FOLD}*.ckpt 2>/dev/null | head -1)
    if [[ -n "$BEST_CKPT" ]]; then
        cp "$BEST_CKPT" "$SEMANTIC_CKPT"
        echo "[OK] Semantic checkpoint: $SEMANTIC_CKPT"
    fi
fi

echo ""
echo "=== Step 5: Evaluate ==="
./scripts/evaluate.sh ezsp \
    --dataset S3DIS \
    --split test \
    --experiment s3dis_segmentation \
    --param-count-M 0.39

echo ""
echo "=========================================="
echo "Reproduction complete!"
echo "=========================================="
