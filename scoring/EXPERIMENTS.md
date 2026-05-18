# Experiment Overview

Completed score experiments:

- `s3dis_partition_area5`: current compact sparse-convolution EZ-SP run scored
  51.33 oracle mIoU with 0.062M transition-network parameters across 16
  held-out Area 5 rooms sampled at 8192 points per room. The matched-budget
  `grid_partition` baseline scored 29.52 oracle mIoU with about the same
  number of superpoints per room. This validates that learned transition
  embeddings outperform a same-scale spatial tessellation, but the current
  scored artifact used an extra embedding normalization not present in the
  official EZ-SP transform. The next run removes that normalization while
  keeping the paper's `lambda=0.02` contour-prior setting.

`s3dis_partition_area5` checks whether
the partition stage creates superpoints that mostly stay inside semantic
regions on held-out S3DIS Area 5. The score is computed by assigning each
superpoint its majority ground-truth class and measuring mIoU, so it isolates
partition quality before the downstream semantic classifier. The companion
constraint is the parameter count of the transition network, which prevents a
future run from improving partition quality simply by using a much larger
embedding model.

The packaged `grid_partition` baseline forms superpoints from a spatial voxel
grid tuned to approximately the same number of superpoints per room. It uses
the same oracle majority-label scoring protocol and provides a non-learned
same-scale comparison for compact reproduction runs.

The next optional scored entry would be `s3dis_area5`, which tests held-out
indoor 3D semantic segmentation quality while preserving the lightweight
model-size constraint.
