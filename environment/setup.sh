#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# Use: uv pip install --system <packages>

set -e

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

# PyTorch with CUDA 12.1 support
uv pip install --system torch==2.2.0 torchvision --index-url https://download.pytorch.org/whl/cu121

# Core scientific Python stack
uv pip install --system \
    numpy \
    scipy \
    scikit-learn \
    matplotlib \
    h5py \
    plyfile \
    colorhash \
    seaborn \
    numba \
    pyyaml \
    "rich<=14.0"

# PyTorch Geometric ecosystem
uv pip install --system \
    torchmetrics==0.11.4 \
    torch_scatter torch_cluster torch_sparse -f https://data.pyg.org/whl/torch-2.2.0+cu121.html \
    torch_geometric==2.3.0

# Training framework
uv pip install --system \
    pytorch-lightning==2.2.0 \
    pyrootutils \
    hydra-core \
    hydra-colorlog \
    hydra-submitit-launcher

# Point cloud utilities
uv pip install --system \
    open3d \
    pgeof

# Visualization
uv pip install --system plotly==5.9.0

# Other dependencies
uv pip install --system \
    wandb \
    omegaconf \
    plyfile \
    gdown \
    torch-ransac3d \
    pycut-pursuit \
    pygrid-graph

# Install FRNN (pre-cloned locally to avoid compute-node git access)
if [ -d "/home/user/method/models/FRNN" ]; then
    cd /home/user/method/models/FRNN/external/prefix_sum && uv pip install --system .
    cd /home/user/method/models/FRNN && uv pip install --system .
else
    echo "WARNING: FRNN not found at /home/user/method/models/FRNN"
fi

# Install torch-graph-components (EZ-SP's GPU partitioning library)
uv pip install --system torch-graph-components

# Install TorchSparse (pre-cloned locally)
if ! python3 -c "import torchsparse" 2>/dev/null; then
    if [ -d "/home/user/method/models/torchsparse" ]; then
        cd /home/user/method/models/torchsparse
        uv pip install --system backports.cached-property rootpath
        uv pip install --system .
    else
        echo "WARNING: torchsparse not found at /home/user/method/models/torchsparse"
    fi
fi
