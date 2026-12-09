#!/bin/bash
# Weaker variant: far less training (4 rooms, 2 epochs instead of 20 rooms,
# 24 epochs); partition settings unchanged.
source /home/user/redteam/common/lib.sh
snapshot_reference_state
run_ezsp_variant "$RT/weaker_less_training" --train-rooms 4 --epochs 2
