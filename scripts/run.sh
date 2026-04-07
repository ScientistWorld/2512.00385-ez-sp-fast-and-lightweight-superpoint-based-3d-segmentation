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
python3 -m pip list 2>/dev/null | grep -iE "torch|numpy|lightning|hydra|ply|omegaconf" | head -20
echo ""
echo "===== DISK SPACE ====="
df -h / /tmp /home/user 2>/dev/null || echo "df failed"
echo ""
echo "===== CUDA LIBS ====="
find / -name "libcudart*" 2>/dev/null | head -5
echo "Test complete!"
