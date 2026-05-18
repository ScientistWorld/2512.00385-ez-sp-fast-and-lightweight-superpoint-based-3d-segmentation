#!/bin/bash
# Score the existing final prediction artifacts on the visible train slice and
# held-out test slice. This job is CPU-only post-hoc evaluation; it must not
# retrain or regenerate method outputs.
set -euo pipefail
cd /home/user

echo "===== EVALUATE TRAIN SLICE (started at $(date)) ====="
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
bash /home/user/scripts/evaluate_train.sh

echo "===== EVALUATE TEST SLICE (started at $(date)) ====="
bash /home/user/scripts/evaluate_test.sh

echo "===== DONE (finished at $(date)) ====="
