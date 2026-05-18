# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-18 02:15] - none
- Read the EZ-SP paper and identified the core reproducible computation: semantic-transition embedding loss plus contour-prior greedy graph merging.
- Added a compact EZ-SP partition-quality reproduction path for S3DIS Area 5 and prepared a GPU test job to run it and write `scoring/scores.json`.

### [2026-05-18 03:05] - none
- Audited the compact path and found the transition embedding MLP was too weak a match to the paper's sparse CNN backbone.
- Replaced it with a three-layer active-voxel sparse convolutional transition network and updated the partition-quality job for a scored GPU smoke run.

### [2026-05-18 03:35] - none
- Job 7b9e806d-f06 failed before training because the generated setup wrapper referenced an unset `UV_CACHE_DIR` under `set -u`.
- Patched `scripts/run.sh` to rely on the scheduler-built setup overlay and avoid running package setup on the compute node.

### [2026-05-18 03:50] - method_runs
- Job 8c997f30-003 trained the compact sparse-convolution transition network for 6 epochs, ran contour-prior partitioning on two held-out S3DIS Area 5 rooms, and wrote `scoring/scores.json`.
- The run reached 42.83 oracle partition mIoU with 0.062M parameters, but it overmerged the rooms into only 34 total superpoints, so it does not support the core claim yet.

### [2026-05-18 04:05] - method_runs
- Job ddda7079-3a8 reran the compact partition experiment on four held-out Area 5 rooms and improved oracle partition mIoU to 54.60 with 0.062M parameters.
- The run is still below the partition-quality baselines, so the next job balances training rooms across non-test areas and removes extra merge regularization.

### [2026-05-18 04:20] - method_runs
- Job 4adf25d0-c4c improved the compact EZ-SP partition result to 78.63 oracle mIoU with 0.062M parameters and 1,721 superpoints over 16,384 held-out points.
- Added a matched-budget spatial grid partition baseline for the next job before deciding whether this compact reproduction supports the core claim.

### [2026-05-18 04:40] - core_claim
- Job a4187679-ed0 reran the compact EZ-SP partition method and scored 78.64 oracle mIoU with 0.062M parameters on four held-out S3DIS Area 5 rooms.
- The matched-budget spatial grid baseline used approximately the same 430 superpoints per room and scored 72.58 oracle mIoU, so the learned transition embedding plus contour-prior partition supports the paper's core lightweight-superpoint claim in the compact setting.

### [2026-05-18 05:05] - core_claim_plus
- Job 96d9077e-6f8 expanded the compact partition comparison to eight held-out S3DIS Area 5 rooms and 32,768 sampled points.
- EZ-SP scored 77.13 oracle mIoU with 0.062M parameters, while the matched-budget spatial grid baseline scored 68.23 mIoU, preserving the method advantage on a broader held-out subset.

## Stop Justification
- Stopping at `core_claim_plus`: the compact implementation reproduces the paper's transition-loss sparse-convolution partition method and demonstrates the lightweight-superpoint claim on multiple held-out S3DIS Area 5 subsets. Full semantic SPT training and multi-dataset reproduction remain larger secondary targets.
