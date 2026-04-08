#!/bin/bash
# Environment and GPU test
# Run inside the container on compute node
set -e
cd /home/user

echo "===== ENVIRONMENT TEST ====="
echo "Python: $(python3 --version)"
echo "GPU available: $(nvidia-smi -L 2>&1 || echo 'nvidia-smi not available')"
echo ""
python3 -c "
import torch
print('Torch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA device:', torch.cuda.get_device_name(0))
    print('CUDA capability:', torch.cuda.get_device_capability(0))
" 2>&1
echo ""
echo "===== PACKAGES ====="
python3 -m pip list 2>/dev/null | grep -iE "torch|numpy|lightning|hydra|ply|omegaconf|matplotlib|scipy" | head -30
echo ""
echo "===== OPTIONAL PACKAGES ====="
python3 -c "import torch_geometric; print('torch_geometric:', torch_geometric.__version__)" 2>/dev/null || echo "torch_geometric: NOT INSTALLED"
python3 -c "import torchsparse; print('torchsparse: AVAILABLE')" 2>/dev/null || echo "torchsparse: NOT INSTALLED"
python3 -c "import torch_graph_components; print('torch_graph_components: AVAILABLE')" 2>/dev/null || echo "torch_graph_components: NOT INSTALLED"
python3 -c "import frnn; print('FRNN: AVAILABLE')" 2>/dev/null || echo "FRNN: NOT INSTALLED"
echo ""
echo "===== DISK SPACE ====="
df -h / /tmp /home/user 2>/dev/null || echo "df failed"
echo ""
echo "===== SUPERPOINTTRANSFORMER REPO ====="
ls /home/user/method/superpoint_transformer/ 2>/dev/null || echo "NOT FOUND"
echo ""
echo "===== S3DIS CHECK ====="
if [ -d "/home/user/shared/datasets/Stanford3dDataset_v1.2" ]; then
    echo "S3DIS found in shared/datasets"
elif [ -d "/home/user/data/Stanford3dDataset_v1.2" ]; then
    echo "S3DIS found in workspace data"
else
    echo "S3DIS not found - need to download"
fi
echo ""
echo "===== LOCAL MODELS ====="
ls /home/user/method/models/ 2>/dev/null || echo "No local models"
echo "Test complete!"