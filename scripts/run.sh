#!/bin/bash
# Environment test — verify container builds and packages work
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
echo "===== CORE PACKAGES ====="
python3 -m pip list 2>/dev/null | grep -iE "torch|numpy|lightning|hydra|ply|omegaconf|matplotlib|scipy" | head -20
echo ""
echo "===== GPU PACKAGES ====="
python3 -c "import torch_geometric; print('torch_geometric:', torch_geometric.__version__)" 2>/dev/null || echo "torch_geometric: NOT INSTALLED"
python3 -c "import torchsparse; print('torchsparse: AVAILABLE')" 2>/dev/null || echo "torchsparse: NOT INSTALLED"
python3 -c "import torch_graph_components; print('torch_graph_components: AVAILABLE')" 2>/dev/null || echo "torch_graph_components: NOT INSTALLED"
python3 -c "import frnn; print('FRNN: AVAILABLE')" 2>/dev/null || echo "FRNN: NOT INSTALLED"
python3 -c "import pycut_pursuit; print('pycut_pursuit: AVAILABLE')" 2>/dev/null || echo "pycut_pursuit: NOT INSTALLED"
python3 -c "import pygrid_graph; print('pygrid_graph: AVAILABLE')" 2>/dev/null || echo "pygrid_graph: NOT INSTALLED"
echo ""
echo "===== S3DIS CHECK ====="
if [ -d "/home/user/data/s3dis/raw/Area_1" ]; then
    echo "S3DIS found: $(ls /home/user/data/s3dis/raw/ | wc -l) areas"
elif [ -f "/home/user/data/s3dis/Stanford3dDataset_v1.2.zip" ]; then
    echo "S3DIS zip found: $(du -sh /home/user/data/s3dis/Stanford3dDataset_v1.2.zip)"
else
    echo "S3DIS not found"
fi
echo ""
echo "===== SUPERPOINTTRANSFORMER REPO ====="
ls /home/user/method/superpoint_transformer/src/ 2>/dev/null | head -10 || echo "SPT src not found"
echo ""
echo "Test complete!"
