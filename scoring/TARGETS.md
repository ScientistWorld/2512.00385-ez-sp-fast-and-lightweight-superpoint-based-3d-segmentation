# Evaluation Targets

## Initial Core: s3dis_partition_area5
Tests the paper's partition-stage claim on held-out S3DIS Area 5: learned
transition embeddings plus contour-prior graph merging should produce
semantically coherent superpoints.
- **Benefit metric**: oracle majority-label `mIoU` reported through the standard
  `mIoU` field (higher is better)
- **Constraint metric**: `param_count_M` for the transition embedding network
  (lower is better, must remain in the paper's lightweight regime)
- **Evaluation**: `bash scripts/evaluate.sh ezsp --dataset S3DIS --experiment s3dis_partition_area5 --pred-dir predictions/ezsp_partition_area5 --param-count-M 0.062`
- **Same-scale baseline**: `bash scripts/baseline.sh grid_partition` scores a
  matched-budget spatial grid partition under the same experiment.

## Primary: s3dis_area5
Tests whether a lightweight 3D semantic segmentation system can reach strong
held-out Area 5 performance on S3DIS.
- **Benefit metric**: `mIoU` (higher is better)
- **Constraint metric**: `param_count_M` (lower is better, must stay in the
  paper's lightweight regime)
- **Evaluation**: `bash scripts/evaluate.sh ezsp --dataset S3DIS --experiment s3dis_area5 --s3dis-fold 5 --pred-dir <prediction_dir> --param-count-M <count>`

## Primary: s3dis_segmentation
Tests whether performance holds under the paper's full six-fold S3DIS protocol.
- **Benefit metric**: `mIoU` (higher is better)
- **Constraint metrics**: `param_count_M` (lower is better) and, when measured
  under the same protocol, `throughput_Mpts` (higher is better)
- **Evaluation**: run each fold and aggregate predictions, then call
  `bash scripts/evaluate.sh ezsp --dataset S3DIS --experiment s3dis_segmentation --pred-dir <prediction_dir> --param-count-M <count>`

## Generalization: kitti360_segmentation
Tests whether the same problem formulation transfers to outdoor street-level
LiDAR segmentation.
- **Benefit metric**: `mIoU` (higher is better)
- **Evaluation**: `bash scripts/evaluate.sh ezsp --dataset KITTI-360 --experiment kitti360_segmentation --pred-dir <prediction_dir>`

## Generalization: dales_segmentation
Tests whether the same problem formulation transfers to large-scale aerial
LiDAR segmentation.
- **Benefit metric**: `mIoU` (higher is better)
- **Evaluation**: `bash scripts/evaluate.sh ezsp --dataset DALES --experiment dales_segmentation --pred-dir <prediction_dir>`

## Ablation: ablation_hierarchy
Tests whether multi-level segmentation structure matters on S3DIS Area 5.
- **Benefit metric**: `mIoU` (higher is better)
- **Evaluation**: score the compared variants with `--experiment ablation_hierarchy`.

## Ablation: ablation_partition
Tests whether the partitioning procedure is responsible for the Area 5 result.
- **Benefit metric**: `mIoU` (higher is better)
- **Evaluation**: score the compared variants with `--experiment ablation_partition`.
