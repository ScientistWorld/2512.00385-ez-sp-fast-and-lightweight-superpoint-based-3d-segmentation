#!/bin/bash
# End-to-end compact reproduction of the EZ-SP core claim.
#
# The full paper also trains an SPT semantic segmentation head. Under the
# current budget, the validated reproduction target is the paper's learned
# transition embedding plus contour-prior superpoint partition on S3DIS Area 5,
# scored by oracle majority-label mIoU against a matched grid baseline.
set -euo pipefail
cd /home/user

bash /home/user/scripts/run.sh
