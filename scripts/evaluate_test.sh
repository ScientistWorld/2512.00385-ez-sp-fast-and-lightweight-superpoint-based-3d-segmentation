#!/bin/bash
# Hidden test. No arguments: scores every method directory under predictions/
# (plus the `ezsp` slot, which scores 0 when absent) with eval/test/ and writes
# scoring/scores_test.json. The previous file is removed first, so a crash can
# never leave stale numbers behind.
set -uo pipefail
cd /home/user
OUT=/home/user/scoring/scores_test.json
rm -f "$OUT"
python3 /home/user/eval/test/evaluate.py \
    --predictions-root "${PREDICTIONS_ROOT:-/home/user/predictions}" \
    --output "$OUT"
