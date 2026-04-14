#!/bin/bash
# Setup: fix numpy, build FRNN + torchsparse from source, install pygrid_graph.
# Source trees are copied into SIF via %files (not cloned at build time).

set -e

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1
export UV_NO_PROGRESS=1
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH
export MAX_JOBS=4

echo "[setup] Starting at $(date)"

# === FIX NUMPY (torch 2.2.0 needs numpy 1.x, overlay has 2.2.6) ===
echo "[setup] Fixing numpy..."
uv pip install --system --no-cache "numpy<2" 2>&1 | tail -3

# === Build FRNN ===
echo "[setup] Building FRNN..."
if python3 -c "import frnn; print('FRNN OK')" 2>/dev/null; then
    echo "[setup] FRNN already installed"
else
    # Install build deps
    uv pip install --system --no-cache backports.cached-property rootpath ninja 2>&1 | tail -2

    # Build prefix_sum first
    cd /home/user/method/models/FRNN/external/prefix_sum
    uv pip install --system --no-cache . 2>&1 | tail -3
    cd /home/user

    # Build FRNN with CUDA
    cd /home/user/method/models/FRNN
    FORCE_CUDA=1 uv pip install --system --no-cache . 2>&1 | tail -5
    cd /home/user
    echo "[setup] FRNN built"
fi

# === Build torchsparse ===
echo "[setup] Building torchsparse..."
if python3 -c "import torchsparse; print('torchsparse OK')" 2>/dev/null; then
    echo "[setup] torchsparse already installed"
else
    # Install sparsehash headers (needed for torchsparse)
    apt-get update -qq && apt-get install -y --no-install-recommends libsparsehash-dev && rm -rf /var/lib/apt/lists/* 2>/dev/null || true

    # Build torchsparse
    cd /home/user/method/models/torchsparse
    FORCE_CUDA=1 MAX_JOBS=4 uv pip install --system --no-cache . 2>&1 | tail -5
    cd /home/user
    echo "[setup] torchsparse built"
fi

# === Fix pygrid_graph ===
echo "[setup] Installing pygrid_graph..."
if python3 -c "import pygrid_graph; print('pygrid_graph OK')" 2>/dev/null; then
    echo "[setup] pygrid_graph already installed"
else
    uv pip install --system --no-cache pygrid-graph 2>&1 | tail -2
fi

echo "[setup] Done at $(date)"

# Summary
echo ""
echo "[setup] === SUMMARY ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)" 2>/dev/null
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())" 2>/dev/null
python3 -c "import torch_geometric; print('torch_geometric:', torch_geometric.__version__)" 2>/dev/null
python3 -c "import torchsparse; print('torchsparse: OK')" 2>/dev/null || echo "torchsparse: MISSING"
python3 -c "import frnn; print('FRNN: OK')" 2>/dev/null || echo "FRNN: MISSING"
python3 -c "import pygrid_graph; print('pygrid_graph: OK')" 2>/dev/null || echo "pygrid_graph: MISSING"