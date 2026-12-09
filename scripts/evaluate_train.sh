#!/bin/bash
# Visible evaluation on the validation rooms. No arguments: scores every method
# directory under predictions/ (plus the `ezsp` slot) with eval/train/ and
# writes scoring/scores_train.json. Requires data/downloads/s3dis_vox (built by
# `python3 -m data.s3dis_tools.prepare`).
set -uo pipefail
cd /home/user
OUT=/home/user/scoring/scores_train.json
rm -f "$OUT"
python3 /home/user/eval/train/evaluate.py \
    --predictions-root "${PREDICTIONS_ROOT:-/home/user/predictions}" \
    --output "$OUT"
