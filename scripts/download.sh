#!/bin/bash
# Download all data and models needed for the EZ-SP paper reproduction.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: ~6 GB
#   - S3DIS: ~5.15 GB (from HuggingFace)
#
# Estimated download time: ~30-60 minutes depending on connection speed

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="/home/user"

echo "=========================================="
echo "EZ-SP Data Download"
echo "=========================================="

# --------------------------------------------------------------------------- #
# S3DIS Dataset (Stanford 3D Indoor Spaces)
# --------------------------------------------------------------------------- #
# Paper: Armeni et al., "3D Semantic Parsing of Large-Scale Indoor Spaces", CVPR 2016
# Website: http://buildingparser.stanford.edu/dataset.html
# Mirror: HuggingFace (cminst/S3DIS) - Apache 2.0 licensed mirror
#
# IMPORTANT: The non-aligned version (Stanford3dDataset_v1.2.zip) is required.
# The aligned version does NOT contain Area_*_alignmentAngle.txt files.

DOWNLOAD_ROOT="$ROOT/data/downloads"
S3DIS_DIR="$DOWNLOAD_ROOT/s3dis"
mkdir -p "$S3DIS_DIR"

S3DIS_ZIP="$S3DIS_DIR/Stanford3dDataset_v1.2.zip"

if [[ -f "$S3DIS_ZIP" ]] && [[ $(stat -c%s "$S3DIS_ZIP" 2>/dev/null || echo 0) -gt 5000000000 ]]; then
    echo "[OK] S3DIS zip already exists and looks complete: $(du -sh $S3DIS_ZIP)"
elif [[ -d "$S3DIS_DIR/raw/Area_1" ]]; then
    echo "[OK] S3DIS already extracted at $S3DIS_DIR/raw/"
elif [[ -f "$S3DIS_ZIP" ]]; then
    echo "[PARTIAL] S3DIS zip exists but may be incomplete: $(du -sh $S3DIS_ZIP)"
    echo "[INFO] Re-downloading..."
    rm -f "$S3DIS_ZIP"
    wget --progress=bar:force:noscroll \
         --no-clobber \
         -O "$S3DIS_ZIP" \
         "https://huggingface.co/datasets/cminst/S3DIS/resolve/main/Stanford3dDataset_v1.2.zip"
else
    echo "[DOWNLOAD] S3DIS from HuggingFace..."
    wget --progress=bar:force:noscroll \
         --no-clobber \
         -O "$S3DIS_ZIP" \
         "https://huggingface.co/datasets/cminst/S3DIS/resolve/main/Stanford3dDataset_v1.2.zip"
fi

# Verify the zip
if [[ -f "$S3DIS_ZIP" ]]; then
    SIZE=$(stat -c%s "$S3DIS_ZIP" 2>/dev/null || echo 0)
    if [[ $SIZE -lt 5000000000 ]]; then
        echo "[WARN] S3DIS zip may be incomplete (${SIZE} bytes, expected ~5.15 GB)"
    else
        echo "[OK] S3DIS zip verified: $(du -sh $S3DIS_ZIP)"
    fi
fi

# Check if raw data exists
if [[ -d "$S3DIS_DIR/raw/Area_1" ]]; then
    echo "[OK] S3DIS raw data found at $S3DIS_DIR/raw/"
elif [[ -f "$S3DIS_ZIP" ]] && [[ $(stat -c%s "$S3DIS_ZIP") -gt 5000000000 ]]; then
    echo "[INFO] S3DIS zip found. Will be extracted by superpoint_transformer data module."
fi

# Keep the method-facing path stable while keeping fetched public data under
# data/downloads, the only gitignored data subdirectory. If this workspace
# already has a real data/s3dis directory from an earlier run, leave it in
# place; fresh clones will get a symlink.
if [[ -L "$ROOT/data/s3dis" || ! -e "$ROOT/data/s3dis" ]]; then
    ln -sfn downloads/s3dis "$ROOT/data/s3dis"
else
    echo "[OK] Existing method-facing S3DIS directory found: $ROOT/data/s3dis"
fi

echo ""
echo "=========================================="
echo "Download Summary"
echo "=========================================="
echo ""
echo "Data directories:"
echo "  S3DIS download: $S3DIS_DIR"
echo "  S3DIS method path: $ROOT/data/s3dis"

if [[ -f "$S3DIS_ZIP" ]] && [[ $(stat -c%s "$S3DIS_ZIP" 2>/dev/null || echo 0) -gt 5000000000 ]]; then
    echo "[OK] S3DIS data ready"
else
    echo "[WAIT] S3DIS download in progress or incomplete"
fi

echo ""
echo "Next steps:"
echo "  1. Run container build: container.def will be built by the scheduler"
echo "  2. Preprocess dataset: python -m src.datamodules.s3dis (inside container)"
echo "  3. Train models: ./scripts/reproduce.sh"
echo "  4. Evaluate: ./scripts/evaluate.sh"
