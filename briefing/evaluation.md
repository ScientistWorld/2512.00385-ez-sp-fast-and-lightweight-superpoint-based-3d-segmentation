# Evaluation

## Experiment `s3dis_partition_area5`

Superpoint purity on held-out S3DIS Area 5 (68 rooms, 3 cm voxels) at three
fixed superpoint budgets.

| level | voxels per superpoint (average) | budget |
|---|---|---|
| `coarse` | 1080 | `n_voxels // 1080` |
| `mid` | 360 | `n_voxels // 360` |
| `fine` | 120 | `n_voxels // 120` |

`n_voxels` is the total number of voxels of the split; the budget is shared
by all rooms of the split.

### Scored metrics (all higher is better, coefficient 1.0 each)

- `oracle_mIoU_coarse`, `oracle_mIoU_mid`, `oracle_mIoU_fine`: for each
  level, every submitted superpoint is split into its 26-connected pieces;
  each piece receives the majority ground-truth class of its voxels; the
  resulting voxel labels are scored with mean intersection-over-union over
  the 13 classes (voxels without annotation are ignored). This is the upper
  bound on the accuracy of any classifier that labels whole superpoints.

### Failure

If any level is missing, unreadable, not a 1-D integer array of the right
length, has ids outside `[0, 2^31)`, or has more pieces than its budget, the
run fails and **every** metric is 0.

## Submission format

For each split `s` in `val` and `test` and each level `l`:
`predictions/<method>/<s>/<l>.npy`, a 1-D integer array with one superpoint id
per voxel, rooms concatenated in the order of `data/splits.json`, voxels in
each room's stored order (`data/downloads/s3dis_vox/<room>.npz`). Ids need
only be unique within a room. `data/s3dis_tools/benchmark.py` has loaders,
the budgets and a piece counter.

## Running

- `bash scripts/evaluate_train.sh` (no arguments): scores every directory
  under `predictions/` on the 41 `val` rooms and writes
  `scoring/scores_train.json`.
- The hidden test scores every directory under `predictions/` on Area 5 the
  same way and writes `scoring/scores_test.json`. The method slot `ezsp` is
  always reported: write your method's partitions to `predictions/ezsp/`
  (it scores 0 if absent).

Nothing a method writes besides the partition arrays is read (no
self-reported counts, parameters or scores). Wall-clock time is not scored.
