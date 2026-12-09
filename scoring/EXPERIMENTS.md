# Experiment Overview

## `s3dis_partition_area5`

Establishes how semantically pure a partition of real indoor scans into
contiguous superpoints can be for a fixed number of superpoints. Purity is
measured as oracle mIoU: every superpoint takes the majority label of its
voxels, which upper-bounds any classifier that labels whole superpoints.

The test is held-out S3DIS Area 5 (68 rooms, about 9 million 3 cm voxels),
whose labels are never available on the method side. Three budgets (one
superpoint per 1080, 360 and 120 voxels on average) sample the
purity-versus-count curve the paper reports; a method must deliver a
partition at each budget, and over-budget or invalid output scores 0. Fixing
the count rules out trivially pure partitions (one superpoint per voxel, very
fine grids) and makes methods comparable at equal cost to the downstream
classifier.

A regular voxel grid at the same budgets is the reference baseline; the
learned reference partition must beat it at every budget. The visible
evaluation on 41 validation rooms from the other areas uses the identical
protocol.
