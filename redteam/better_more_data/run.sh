#!/bin/bash
# Better variant: same method and partition settings as the reference, but the
# transition network sees all ~204 training rooms (Areas 1-4, 6) instead of 20,
# with 4096 instead of 2048 points per room, for the same 24 epochs.
source /home/user/redteam/common/lib.sh
snapshot_reference_state
run_ezsp_variant "$RT/better_more_data" --train-rooms 1000 --train-points 4096
