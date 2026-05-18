# Evaluation

## Primary Metrics

- `mIoU`: mean Intersection over Union across semantic classes. Higher is
  better and this is the primary quality metric.
- `OA`: overall point accuracy. Higher is better.
- `mAcc`: mean per-class accuracy. Higher is better.

The compact reproduced experiment also reports partition quality as oracle
majority-label `mIoU`: each region receives its majority ground-truth class and
the resulting dense labels are scored normally. This isolates whether the
regions are semantically coherent before any downstream classifier is considered.

## Constraint Metrics

- `param_count_M`: trainable parameter count in millions. Lower is better.

Wall-clock runtime, throughput, and memory usage are useful diagnostics but are
not scored here because they vary with hardware and runtime environment. Future
scoring extensions should prefer machine-independent constraints such as
parameter count, FLOPs, or samples processed.

## Dataset Protocols

- S3DIS Area 5 uses Area 5 as the held-out evaluation split.
- S3DIS 6-fold evaluation averages over the six official held-out area folds.
- KITTI-360 and DALES use the splits recorded in `scoring/reference.json`.

All submissions must produce prediction artifacts first, then run
`scripts/evaluate.sh` or the train/test slice evaluators. The evaluation code
reads saved predictions and targets; it must not call a method implementation
or regenerate predictions internally.

## Active Reproduced Experiment

The packaged compact gym currently scores `s3dis_partition_area5`. The method
submission artifact is a prediction directory containing `pred.npy` and
`target.npy`. The evaluator computes oracle majority-label `mIoU` plus the
reported `param_count_M` constraint. `scripts/evaluate_train.sh` and
`scripts/evaluate_test.sh` score deterministic complementary slices of the same
prediction artifacts for visible and held-out checks.
