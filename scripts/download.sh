#!/bin/bash
# Download all data and models needed for the EZ-SP paper reproduction.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: ~10 GB
#   - S3DIS: ~6 GB
#   - DALES: ~2 GB
#   - KITTI-360: ~2 GB
#
# During reproduction, prefer downloading to shared directories
# (shared/datasets/, shared/models/) so other papers can reuse them.
# You do not need to run this script during reproduction — it exists
# for future portability. Write it to download to workspace-local
# paths (data/, checkpoints/) instead of the shared directories
# so a future user with just the workspace can run this script and get everything they need.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="/home/user"

# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #

download_if_missing() {
    local url="$1"
    local dest="$2"
    local desc="${3:-file}"

    if [[ -f "$dest" ]]; then
        echo "[SKIP] $desc already exists at $dest"
        return 0
    fi

    local dest_dir="$(dirname "$dest")"
    mkdir -p "$dest_dir"

    echo "[DOWNLOAD] $desc from $url"
    echo "         -> $dest"

    if command -v wget &>/dev/null; then
        wget --progress=bar:force:noscroll \
             --no-clobber \
             -O "$dest" \
             "$url" 2>&1
    elif command -v curl &>/dev/null; then
        curl --progress-bar \
             --retry 3 \
             --location \
             --output "$dest" \
             "$url"
    else
        echo "[ERROR] Neither wget nor curl is available." >&2
        return 1
    fi

    echo "[DONE] $desc downloaded to $dest"
}

# --------------------------------------------------------------------------- #
# S3DIS Dataset (Stanford 3D Indoor Spaces)
# --------------------------------------------------------------------------- #
# Paper: Armeni et al., "3D Semantic Parsing of Large-Scale Indoor Spaces", CVPR 2016
# Website: http://buildingparser.stanford.edu/dataset.html
#
# IMPORTANT: The direct download link below requires acceptance of Stanford's
# terms of use. If the download fails, register manually at:
#   https://docs.google.com/forms/d/e/1FAIpQLScDimvNMCGhy_rmBA2gHfDu3naktRm6A8BPwAWWDv-Uhm6Shw/viewform
# Download the NON-ALIGNED version: Stanford3dDataset_v1.2.zip
# The aligned version (Stanford3dDataset_v1.2_Aligned_Version.zip) does NOT contain
# the required Area_{{i_area:1>6}}_alignmentAngle.txt files.

echo "=========================================="
echo "EZ-SP Data Download"
echo "=========================================="

S3DIS_DIR="$ROOT/data/s3dis"
mkdir -p "$S3DIS_DIR"

S3DIS_ZIP="$S3DIS_DIR/Stanford3dDataset_v1.2.zip"

if [[ -f "$S3DIS_ZIP" ]]; then
    echo "[SKIP] S3DIS archive already exists at $S3DIS_ZIP"
elif [[ -d "$S3DIS_DIR/raw/Area_1" ]]; then
    echo "[SKIP] S3DIS already extracted at $S3DIS_DIR/raw/"
else
    echo ""
    echo "=== S3DIS Dataset ==="
    echo "Register and download from:"
    echo "  https://docs.google.com/forms/d/e/1FAIpQLScDimvNMCGhy_rmBA2gHfDu3naktRm6A8BPwAWWDv-Uhm6Shw/viewform"
    echo ""
    echo "Expected file: Stanford3dDataset_v1.2.zip (non-aligned version, ~6 GB)"
    echo "Place the file at: $S3DIS_ZIP"
    echo ""

    # Attempt direct download from Stanford (may require cookie/session)
    # This URL is derived from the dataset website but may redirect
    S3DIS_URL="https://shareatasets.com/datasets/Stanford3dDataset_v1.2.zip"
    download_if_missing "$S3DIS_URL" "$S3DIS_ZIP" "S3DIS dataset"

    # Verify file looks like a zip
    if [[ -f "$S3DIS_ZIP" ]] && ! file "$S3DIS_ZIP" 2>/dev/null | grep -q "Zip archive\|Zip"; then
        echo "[WARN] Downloaded file may not be a valid ZIP archive."
        echo "       Please download manually from the registration link above."
    fi
fi

# Check if already extracted
if [[ -d "$S3DIS_DIR/raw/Area_1" ]]; then
    echo "[OK] S3DIS raw data found at $S3DIS_DIR/raw/Area_*"
elif [[ -f "$S3DIS_ZIP" ]]; then
    echo "[INFO] S3DIS zip found. Superpoint_transformer will extract automatically"
    echo "       when the dataset is first instantiated (via prepare_data)."
fi

# --------------------------------------------------------------------------- #
# DALES Dataset (Driving in Urban Environments at Laser Scale)
# --------------------------------------------------------------------------- #
# Paper: A. Ware, DALES: A Large-Scale Aerial LiDAR Dataset for Semantic
#        Segmentation, CVPR 2020 Workshop on Long Range LiDAR
# Website: https://sites.google.com/a/udayton.edu/vasari1/research/earth-vision/dales
#
# DALES requires registration. Download the version with intensity and
# instance labels: DALESObjects.tar.gz

DALES_DIR="$ROOT/data/dales"
mkdir -p "$DALES_DIR"

DALES_ZIP="$DALES_DIR/DALESObjects.tar.gz"

if [[ -f "$DALES_ZIP" ]]; then
    echo "[SKIP] DALES archive already exists at $DALES_ZIP"
elif [[ -d "$DALES_DIR/raw/train" ]] || [[ -d "$DALES_DIR/raw/test" ]]; then
    echo "[SKIP] DALES already extracted at $DALES_DIR/raw/"
else
    echo ""
    echo "=== DALES Dataset ==="
    echo "Register and download from:"
    echo "  https://sites.google.com/a/udayton.edu/vasari1/research/earth-vision/dales"
    echo ""
    echo "Expected file: DALESObjects.tar.gz (~2 GB)"
    echo "Place the file at: $DALES_ZIP"
    echo ""

    # Attempt mirror download
    DALES_URL="https://drive.google.com/uc?export=download&id=1YzZKsUSC28epFQDZoN5-Lw08U7r0lUbP"
    download_if_missing "$DALES_URL" "$DALES_ZIP" "DALES dataset"
fi

# --------------------------------------------------------------------------- #
# KITTI-360 Dataset
# --------------------------------------------------------------------------- #
# Paper: Cordts et al., "The Cityscapes Dataset for Semantic Urban
#        Scene Understanding", CVPR 2016 (extended to 3D)
# Website: http://www.cvlibs.net/datasets/kitti-360/download.php
#
# KITTI-360 requires registration. Download:
#   - Train & Val (12 GB): data_3d_semantics.zip
#   - Test (1.2 GB): data_3d_semantics_test.zip

KITTI360_DIR="$ROOT/data/kitti360"
mkdir -p "$KITTI360_DIR"

KITTI360_TRAINVAL="$KITTI360_DIR/data_3d_semantics.zip"
KITTI360_TEST="$KITTI360_DIR/data_3d_semantics_test.zip"

if [[ -f "$KITTI360_TRAINVAL" ]]; then
    echo "[SKIP] KITTI-360 trainval archive already exists"
elif [[ -d "$KITTI360_DIR/raw/data_3d_semantics" ]]; then
    echo "[SKIP] KITTI-360 already extracted at $KITTI360_DIR/raw/"
else
    echo ""
    echo "=== KITTI-360 Dataset ==="
    echo "Register and download from:"
    echo "  http://www.cvlibs.net/datasets/kitti-360/download.php"
    echo ""
    echo "Expected files:"
    echo "  - Train & Val: data_3d_semantics.zip (~12 GB)"
    echo "  - Test:        data_3d_semantics_test.zip (~1.2 GB)"
    echo ""
    echo "Place files at:"
    echo "  $KITTI360_TRAINVAL"
    echo "  $KITTI360_TEST"
fi

# --------------------------------------------------------------------------- #
# Pre-trained checkpoints (superpoint_transformer / EZ-SP)
# --------------------------------------------------------------------------- #
# EZ-SP builds on superpoint_transformer (SPT). Pre-trained checkpoints
# for SPT on S3DIS are available from the superpoint_transformer project.
# If available, download them to skip training.

CKPT_DIR="$ROOT/checkpoints"
mkdir -p "$CKPT_DIR"

echo ""
echo "=== Pre-trained Checkpoints ==="

# SPT (Superpoint Transformer) checkpoints from the official repo
# These serve as baselines and as the foundation for EZ-SP
# Checkpoint URLs are read from the superpoint_transformer releases or README

declare -A SPT_CKPTS=(
    ["spt_s3dis_6fold.ckpt"]="https://github.com/的点/superpoint_transformer/releases/download/v3.0/spt_s3dis_6fold.ckpt"
)

# Note: Pre-trained checkpoints for SPT and EZ-SP should be downloaded from
# the paper's official repository once available. The URLs above are placeholders.
# Replace with actual URLs from the paper's GitHub / Zenodo release page.

for ckpt_name in "${!SPT_CKPTS[@]}"; do
    ckpt_url="${SPT_CKPTS[$ckpt_name]}"
    ckpt_path="$CKPT_DIR/$ckpt_name"
    download_if_missing "$ckpt_url" "$ckpt_path" "checkpoint $ckpt_name"
done

# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #

echo ""
echo "=========================================="
echo "Download Summary"
echo "=========================================="
echo ""
echo "Data directories:"
echo "  S3DIS:    $S3DIS_DIR"
echo "  DALES:    $DALES_DIR"
echo "  KITTI-360: $KITTI360_DIR"
echo "  Checkpoints: $CKPT_DIR"
echo ""

if [[ -f "$S3DIS_ZIP" ]] || [[ -d "$S3DIS_DIR/raw/Area_1" ]]; then
    echo "[OK] S3DIS data ready"
else
    echo "[WAIT] S3DIS requires manual download (see instructions above)"
fi

if [[ -f "$DALES_ZIP" ]] || [[ -d "$DALES_DIR/raw" ]]; then
    echo "[OK] DALES data ready"
else
    echo "[WAIT] DALES requires manual download (see instructions above)"
fi

if [[ -d "$KITTI360_DIR/raw/data_3d_semantics" ]]; then
    echo "[OK] KITTI-360 data ready"
else
    echo "[WAIT] KITTI-360 requires manual download (see instructions above)"
fi

echo ""
echo "Next steps:"
echo "  1. Preprocess datasets: cd method/superpoint_transformer && python -m src.datamodules.s3dis"
echo "  2. Train models: ./scripts/reproduce.sh"
echo "  3. Evaluate: ./scripts/evaluate.sh ezsp --dataset S3DIS"
echo ""
