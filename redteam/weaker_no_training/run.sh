#!/bin/bash
# Weaker variant: key idea removed - the transition embedding is never trained
# (0 epochs, random initialisation); partition settings unchanged.
source /home/user/redteam/common/lib.sh
snapshot_reference_state
run_ezsp_variant "$RT/weaker_no_training" --epochs 0
