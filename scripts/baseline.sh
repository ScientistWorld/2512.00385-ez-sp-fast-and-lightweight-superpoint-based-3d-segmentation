#!/bin/bash
# Baselines under the same superpoint budgets.
#   grid_partition        - the paper's "Voxelization" baseline (no learning)
#   ablation_handcrafted  - the paper's ablation A: same merge on handcrafted
#                           geometric + colour features, no learned embedding
# Usage: bash scripts/baseline.sh [grid_partition|ablation_handcrafted]
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user
case "${1:-grid_partition}" in
    grid_partition) python3 baseline/grid_partition.py ;;
    ablation_handcrafted)
        python3 -m method.ezsp.predict --method ablation_handcrafted --features handcrafted ;;
    *) echo "unknown baseline '$1' (grid_partition | ablation_handcrafted)" >&2; exit 2 ;;
esac
