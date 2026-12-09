# Evaluation Targets

## `s3dis_partition_area5` (weight 1.0)

Superpoint purity on held-out S3DIS Area 5 (68 rooms, 3 cm voxels) at three
fixed superpoint budgets: one superpoint per 1080, 360 and 120 voxels on
average (the paper's Fig. 5a range).

| metric | direction | coefficient |
|---|---|---|
| `oracle_mIoU_coarse` | higher | 1.0 |
| `oracle_mIoU_mid` | higher | 1.0 |
| `oracle_mIoU_fine` (primary) | higher | 1.0 |

Constraint (enforced by the evaluator): the number of superpoints, counted
as 26-connected pieces, must fit each budget; otherwise, or if any level is
missing or malformed, every metric is 0.

- Reproduced method slot: `ezsp` (`predictions/ezsp/`).
- Baseline: `grid_partition` (the paper's Voxelization baseline at the same
  budgets).
- Paper reference (Fig. 4, all folds, ~1 superpoint per 115-120 voxels):
  EZ-SP 93.9, PCP 91.3, VCCS 90.0 oracle mIoU (context, not a target).

The other paper results (semantic segmentation on S3DIS/KITTI-360/DALES,
ablations) are kept under `_paper_reported_experiments` in
`scoring/reference.json` and are not scored.
