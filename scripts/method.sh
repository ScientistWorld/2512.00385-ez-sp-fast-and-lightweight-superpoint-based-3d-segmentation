#!/bin/bash
# Train the reproduced EZ-SP partition model and write its partitions of the
# val and test rooms at the three budgets to predictions/ezsp/.
# Requires: bash scripts/download.sh, then python3 -m data.s3dis_tools.prepare
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user
SEED="${SEED:-0}"
python3 -m method.ezsp.train --out "checkpoints/ezsp/seed${SEED}" --seed "$SEED"
python3 -m method.ezsp.predict --method ezsp --checkpoint "checkpoints/ezsp/seed${SEED}/model.pt"
