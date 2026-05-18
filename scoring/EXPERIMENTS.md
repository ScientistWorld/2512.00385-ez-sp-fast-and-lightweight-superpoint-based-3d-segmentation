# Experiment Overview

## `s3dis_partition_area5`

This completed experiment evaluates whether a point-cloud partitioner creates
regions that mostly stay within semantic boundaries on held-out S3DIS Area 5.
Each region is assigned its majority ground-truth class, the induced dense
labels are compared with point labels, and the result is reported as `mIoU`.

The current reproduced method artifact scores 83.27 oracle `mIoU` over all 68
held-out Area 5 rooms sampled at 8192 points per room. The included same-scale
spatial grid baseline scores 77.40 oracle `mIoU`. The scored constraint is
`param_count_M`, which prevents future submissions from improving the partition
metric simply by using a much larger trainable system.

This experiment is intentionally about the quality of the saved prediction
artifacts, not about any particular implementation. Future methods can be
evaluated by writing the same `pred.npy` and `target.npy` format and running
the standard evaluator.

## Reference-Only Experiments

`scoring/reference.json` also records the paper's full semantic segmentation,
cross-dataset, and ablation results. Those entries provide context for future
extensions, but they are not active gym targets until corresponding prediction
artifacts are produced and entered in `scoring/scores.json`.
