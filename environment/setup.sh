#!/bin/bash
# Minimal setup: numpy fix + FRNN + torchsparse + pygrid_graph.
# torch + PyG assumed pre-installed in base SIF.
# Uses uv from /usr/local/bin/uv (no --no-cache to use shared cache).

set -e

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1
export UV_NO_PROGRESS=1
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH
export MAX_JOBS=4

echo "[setup] Starting at $(date)"

# === FIX NUMPY (critical — torch 2.2.0 needs numpy 1.x) ===
echo "[setup] Fixing numpy..."
uv pip install --system "numpy<2" 2>&1 | tail -3

# === FRNN ===
echo "[setup] Checking FRNN..."
if python3 -c "import frnn; print('FRNN OK')" 2>/dev/null; then
    echo "[setup] FRNN already installed"
else
    echo "[setup] Installing FRNN build deps..."
    uv pip install --system backports.cached-property rootpath ninja 2>&1 | tail -2
    echo "[setup] Building FRNN prefix_sum..."
    cd /home/user/method/models/FRNN/external/prefix_sum
    uv pip install --system . 2>&1 | tail -3
    cd /home/user
    echo "[setup] Building FRNN main (CUDA)..."
    cd /home/user/method/models/FRNN
    FORCE_CUDA=1 uv pip install --system . 2>&1 | tail -5
    cd /home/user
    echo "[setup] FRNN done"
fi

# === torchsparse ===
echo "[setup] Checking torchsparse..."
if python3 -c "import torchsparse; print('torchsparse OK')" 2>/dev/null; then
    echo "[setup] torchsparse already installed"
else
    echo "[setup] Installing sparsehash..."
    apt-get update -qq && apt-get install -y --no-install-recommends libsparsehash-dev && rm -rf /var/lib/apt/lists/* 2>/dev/null || true
    echo "[setup] Building torchsparse (CUDA)..."
    cd /home/user/method/models/torchsparse
    FORCE_CUDA=1 MAX_JOBS=4 uv pip install --system . 2>&1 | tail -5
    cd /home/user
    echo "[setup] torchsparse done"
fi

# === pygrid_graph ===
echo "[setup] Installing pygrid_graph..."
uv pip install --system pygrid-graph 2>&1 | tail -2

echo "[setup] Done at $(date)"
echo ""
echo "[setup] === SUMMARY ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)" 2>/dev/null
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())" 2>/dev/null
python3 -c "import torch_geometric; print('torch_geometric:', torch_geometric.__version__)" 2>/dev/null
python3 -c "import torchsparse; print('torchsparse: OK')" 2>/dev/null || echo "torchsparse: MISSING"
python3 -c "import frnn; print('FRNN: OK')" 2>/dev/null || echo "FRNN: MISSING"
python3 -c "import pygrid_graph; print('pygrid_graph: OK')" 2>/dev/null || echo "pygrid_graph: MISSING"