# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-18 04:34] - method_runs
- Compact EZ-SP partition reproduction completed on 16 held-out S3DIS Area 5 rooms with 8192 sampled points per room.
- The implemented transition-embedding sparse convolution and graph merge runs end-to-end and writes standard prediction artifacts.
- A previous zero-regularization compact run scored 83.27 oracle mIoU against a 76.38 matched grid baseline, but paper-faithful `lambda=0.02` validation is pending before claiming `core_claim`.

### [2026-05-18 04:43] - method_runs
- Audited continuation artifacts and found `scoring/scores.json` still reflects the earlier zero-regularization compact run.
- Added run provenance fields to `partition_stats.json` and configured the next job to delete stale prediction folders before rerunning the paper's `lambda=0.02` merge setting.
- Structural validation and syntax checks pass; submitting a clean GPU test job to regenerate method and matched-baseline scores.

## Stop Justification
- Not stopping: next submitted job tests the paper's contour-prior regularization setting.
