# Experiment Overview

No reproduced score experiments have completed yet.

The first submitted scored entry is `s3dis_partition_area5`. It checks whether
the partition stage creates superpoints that mostly stay inside semantic
regions on held-out S3DIS Area 5. The score is computed by assigning each
superpoint its majority ground-truth class and measuring mIoU, so it isolates
partition quality before the downstream semantic classifier. The companion
constraint is the parameter count of the transition network, which prevents a
future run from improving partition quality simply by using a much larger
embedding model.

The next expected scored entry is `s3dis_area5`, which tests held-out indoor
3D semantic segmentation quality while preserving the lightweight model-size
constraint.
