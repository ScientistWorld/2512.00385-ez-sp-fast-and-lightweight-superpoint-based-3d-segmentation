#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

FOLD="${1:-5}"

echo "Running EZ-SP reproduction entry point for S3DIS fold ${FOLD}."
echo "For a quick dependency/training smoke test, submit scripts/run.sh instead."

bash /home/user/scripts/reproduce.sh "$FOLD"
