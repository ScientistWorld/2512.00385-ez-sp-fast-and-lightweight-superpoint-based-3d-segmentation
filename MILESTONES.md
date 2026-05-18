# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-18 04:34] - method_runs
- Compact EZ-SP partition reproduction completed on 16 held-out S3DIS Area 5 rooms with 8192 sampled points per room.
- The implemented transition-embedding sparse convolution and graph merge runs end-to-end and writes standard prediction artifacts.
- A previous zero-regularization compact run scored 83.27 oracle mIoU against a 76.38 matched grid baseline, but paper-faithful `lambda=0.02` validation is pending before claiming `core_claim`.

## Stop Justification
- Not stopping: next submitted job tests the paper's contour-prior regularization setting.
