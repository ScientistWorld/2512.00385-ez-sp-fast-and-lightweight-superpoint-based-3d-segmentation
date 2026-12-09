#!/bin/bash
# Review reruns, one GPU each, from copies of the final code (data/downloads bound read-only).
cd /home/user; export PYTHONPATH=/home/user
# copy 1: stored predictions through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: the reference, colour + geometric input (better_geo) and the review probe (1-layer width-16 CNN), all at seed 3
P=/home/user/vpred
python3 -m method.ezsp.train --out vck/vref_s3 --seed 3
python3 -m method.ezsp.predict --method vref_s3 --checkpoint vck/vref_s3/model.pt --splits test --pred-root $P
python3 -m method.ezsp.train --out vck/vgeo_s3 --seed 3 --input rgb_geo
python3 -m method.ezsp.predict --method vbetter_geo_s3 --checkpoint vck/vgeo_s3/model.pt --input rgb_geo --splits test --pred-root $P
python3 -m method.ezsp.train --out vck/vprobe_tiny_s3 --seed 3 --depth 1 --width 16
python3 -m method.ezsp.predict --method vprobe_tiny_s3 --checkpoint vck/vprobe_tiny_s3/model.pt --depth 1 --width 16 --splits test --pred-root $P
python3 eval/test/evaluate.py --predictions-root $P --output redteam/review/vvariants_test.json
# copy 2: the reference from scratch (seed 0)
rm -rf checkpoints/ezsp/seed0 predictions/ezsp && bash scripts/method.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
