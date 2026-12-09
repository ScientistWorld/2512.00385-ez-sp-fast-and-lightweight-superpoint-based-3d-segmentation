#!/bin/bash
# Python setup for the EZ-SP reproduction.
#
# Default mode installs the lightweight dependencies needed for the compact
# EZ-SP partition reproduction in method/ezsp_lite. Set
# EZSP_SETUP_MODE=full to also build the official Superpoint Transformer CUDA
# extension stack once there is enough setup time budget.

set -euo pipefail

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1
export UV_NO_PROGRESS=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH
unset PYTHONHOME
unset PYTHONUSERBASE
export TMPDIR=/tmp
export TMP=/tmp
export TEMP=/tmp
export CUDA_CACHE_PATH=/tmp/cuda_cache
export PATH=/opt/uv/bin:$PATH

echo "[setup] Starting at $(date)"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
cd /tmp

# Some scheduler setup overlays expose /root/pypkgs as the current directory.
# If it contains an unpacked torch source tree, Python's implicit "" sys.path
# entry shadows the installed wheel and import torch fails before setup can
# proceed. Remove only that stale torch overlay and run all checks away from it.
if [ -d /root/pypkgs/torch ] && [ ! -f /root/pypkgs/torch/_C*.so ]; then
    echo "[setup] Removing stale /root/pypkgs/torch source tree that shadows the wheel"
    rm -rf /root/pypkgs/torch /root/pypkgs/torch-*.dist-info
fi

if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install --break-system-packages uv
fi

echo "[setup] Installing Python dependencies..."
uv pip install --system \
    "numpy<2" \
    torch==2.2.0 torchvision==0.17.0 \
    --index-url https://download.pytorch.org/whl/cu121

python3 - <<'PY'
import sys
import torch

print("[setup] active torch:", torch.__version__, "cuda:", torch.version.cuda, "from:", torch.__file__)
if not torch.__version__.startswith("2.2.0"):
    sys.exit("[setup] ERROR: expected torch 2.2.0 to be active")
if torch.version.cuda != "12.1":
    sys.exit(f"[setup] ERROR: expected PyTorch CUDA 12.1 wheel, got {torch.version.cuda}")
PY

uv pip install --system h5py "scipy<1.14"

if [ "${EZSP_SETUP_MODE:-lite}" != "full" ]; then
    echo "[setup] Lite dependency mode complete at $(date)"
    python3 -c "import numpy; print('numpy:', numpy.__version__)"
    python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
    python3 -c "import h5py; print('h5py:', h5py.__version__)"
    python3 -c "import scipy; print('scipy:', scipy.__version__)"
    if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
        return 0
    fi
    exit 0
fi

uv pip install --system \
    pyg_lib torch_scatter torch_sparse torch_cluster \
    -f https://data.pyg.org/whl/torch-2.2.0+cu121.html

uv pip install --system \
    "torch_geometric==2.3.0" \
    "torchmetrics==0.11.4" \
    "pytorch-lightning==2.2.0" \
    lightning-utilities \
    hydra-core hydra-colorlog hydra-submitit-launcher \
    omegaconf pyrootutils rootpath backports.cached-property \
    h5py pandas matplotlib seaborn colorhash numba \
    gdown plyfile pgeof pycut-pursuit pygrid-graph \
    torch-graph-components ninja "rich<=14.0" wandb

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
else
    echo "[setup] ERROR: nvcc was not found; FRNN and TorchSparse cannot be built." >&2
    exit 1
fi

export FORCE_CUDA=1
# Keep setup inside the scheduler's 20-minute limit by compiling the local CUDA
# extensions for the current cluster's H100/H200 generation by default. Future
# runners can override this before setup if they need other GPU architectures.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export MAX_JOBS="${MAX_JOBS:-4}"
echo "[setup] CUDA_HOME=${CUDA_HOME}"
echo "[setup] TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"
"${CUDA_HOME}/bin/nvcc" --version | grep release || true

echo "[setup] Linking official dependencies into superpoint_transformer/src/dependencies..."
mkdir -p /home/user/method/superpoint_transformer/src/dependencies
if [ -d /home/user/method/models/FRNN ]; then
    ln -sfn /home/user/method/models/FRNN /home/user/method/superpoint_transformer/src/dependencies/FRNN
fi

find_cached_wheel() {
    local pattern="$1"
    local cache_root="${_SWARM_UV_CACHE:-${UV_CACHE_DIR:-}}"
    if [ -z "$cache_root" ] || [ ! -d "$cache_root" ]; then
        return 1
    fi
    find "$cache_root" -name "$pattern" -type f -printf '%T@ %p\n' 2>/dev/null \
        | sort -n \
        | tail -n 1 \
        | cut -d' ' -f2-
}

PREFIX_SUM_WHEEL="$(find_cached_wheel 'prefix_sum-0.0.0-cp310-cp310-linux_x86_64.whl' || true)"
FRNN_WHEEL="$(find_cached_wheel 'frnn-0.0.0-cp310-cp310-linux_x86_64.whl' || true)"
TORCHSPARSE_WHEEL="$(find_cached_wheel 'torchsparse-2.1.0-cp310-cp310-linux_x86_64.whl' || true)"

echo "[setup] Building FRNN..."
if python3 -c "import importlib.util; raise SystemExit(importlib.util.find_spec('frnn') is None)" >/dev/null 2>&1; then
    echo "[setup] FRNN already importable"
elif [ -n "$PREFIX_SUM_WHEEL" ] && [ -n "$FRNN_WHEEL" ]; then
    echo "[setup] Installing cached FRNN wheels"
    uv pip install --system --no-index \
        "$PREFIX_SUM_WHEEL" \
        "$FRNN_WHEEL"
else
    cd /home/user/method/models/FRNN/external/prefix_sum
    uv pip install --system --no-build-isolation .
    cd /home/user/method/models/FRNN
    uv pip install --system --no-build-isolation .
fi

echo "[setup] Building TorchSparse..."
if python3 -c "import importlib.util; raise SystemExit(importlib.util.find_spec('torchsparse') is None)" >/dev/null 2>&1; then
    echo "[setup] TorchSparse package already present"
elif [ -n "$TORCHSPARSE_WHEEL" ]; then
    echo "[setup] Installing cached TorchSparse wheel"
    uv pip install --system --no-index "$TORCHSPARSE_WHEEL"
else
    cd /home/user/method/models/torchsparse
    uv pip install --system --no-build-isolation .
fi

cd /home/user

echo "[setup] Done at $(date)"
echo "[setup] === SUMMARY ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python3 -c "import torch_geometric; print('torch_geometric:', torch_geometric.__version__)"
python3 -c "import torch_cluster; print('torch_cluster: OK')"
python3 -c "import importlib.util; assert importlib.util.find_spec('torchsparse') is not None; print('torchsparse: installed; runtime import checked on GPU node')"
python3 -c "import frnn; print('FRNN: OK')"
python3 -c "import grid_graph; print('grid_graph: OK')"
python3 -c "import torch_graph_components; print('torch_graph_components: OK')"
