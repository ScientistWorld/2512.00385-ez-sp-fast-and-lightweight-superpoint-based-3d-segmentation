#!/bin/bash
# TEMPORARY (red-team audit job): run every red-team check. Restored with git afterwards.
set -uo pipefail
cd /home/user
bash /home/user/redteam/run_all.sh
