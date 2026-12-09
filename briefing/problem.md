# Problem Definition

## Task

Partition large indoor 3D point clouds into **superpoints**: spatially
contiguous groups of points that should each lie inside a single semantic
object (floor, wall, chair, table, ...). A downstream classifier then labels
superpoints instead of points, so the partition caps the accuracy any such
pipeline can reach.

The data is S3DIS (Stanford Large-Scale 3D Indoor Spaces): colored point
clouds of office buildings annotated with 13 classes. Every room is
subsampled on a regular 3 cm grid; each occupied grid cell (a *voxel*)
carries its integer grid coordinates, its mean color and, for labelled
rooms, the majority class of its points.

Given only voxel coordinates and colors (no labels), assign every voxel of a
room a superpoint id.

## What is fixed

- Rooms are split into 163 `train` rooms and 41 `val` rooms (Areas 1-4 and 6,
  labelled) and the 68 `test` rooms of Area 5, the standard held-out fold.
  Area 5 labels are not available on the method side.
- A superpoint is a set of voxels that is connected through the 26-voxel
  neighbourhood; a submitted id that covers several disconnected pieces
  counts as several superpoints.
- Each partition is made at three **superpoint budgets**. The budget is the
  total number of superpoints allowed over all rooms of a split, and it is
  proportional to the number of voxels. The method decides how to distribute
  superpoints across rooms and regions.

## Success Criteria

At every budget, superpoints should be as semantically pure as possible:
the more each superpoint stays inside one object, the higher the score
(see `briefing/evaluation.md`). Partitions that exceed a budget, or that are
missing or malformed, count as failed.

## Required Properties

- Learned components may use the labels of the `train` and `val` rooms
  only. No other labelled point-cloud data, and never Area 5 labels.
- The partition model should stay lightweight: at most 100k trainable
  parameters for whatever produces the partition (see
  `scoring/CONSTRAINTS.md`).
- No ensembling of independently trained models.
