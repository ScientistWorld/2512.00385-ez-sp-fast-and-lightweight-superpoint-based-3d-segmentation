#!/bin/bash
# Reference method (scripts/run.sh configuration) rerun with seeds 0, 1, 2.
# Seed 0 should reproduce the gym's own scores_test.json; the spread across the
# three seeds is the noise floor for any claimed improvement.
source /home/user/redteam/common/lib.sh
snapshot_reference_state
HERE="$RT/ref_seeds"
for s in 0 1 2; do
    run_ezsp_variant "$HERE/seed$s" --seed "$s"
done
