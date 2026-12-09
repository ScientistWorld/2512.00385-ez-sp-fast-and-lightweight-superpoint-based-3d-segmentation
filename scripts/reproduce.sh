#!/bin/bash
# End-to-end reproduction of the reference (see scripts/run.sh).
set -euo pipefail
RUN_HARDENING_CHECKS=0 exec bash /home/user/scripts/run.sh
