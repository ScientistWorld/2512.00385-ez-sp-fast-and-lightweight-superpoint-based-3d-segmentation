# Evaluation Targets

## Core: s3dis_partition_area5
Tests the paper's partition-stage claim on held-out S3DIS Area 5: learned
transition embeddings plus contour-prior graph merging should produce
semantically coherent superpoints.
- **Current compact protocol**: all 68 Area 5 rooms, sampled at 8192 points per
  room, with the grid baseline matched to EZ-SP's mean superpoint count.
- **Benefit metric**: oracle majority-label `mIoU` reported through the standard
  `mIoU` field (higher is better)
- **Constraint metric**: `param_count_M` for the transition embedding network
  (lower is better, must remain in the paper's lightweight regime)
- **Evaluation**: `bash scripts/evaluate.sh ezsp --dataset S3DIS --experiment s3dis_partition_area5 --pred-dir predictions/ezsp_partition_area5 --param-count-M 0.062`
- **Same-scale baseline**: `bash scripts/baseline.sh grid_partition` scores a
  matched-budget spatial grid partition under the same experiment.

## Future Extensions
`scoring/reference.json` also records the paper's full semantic segmentation,
generalization, and ablation results. They are kept as reference context, but
they are not active targets for this packaged compact gym until corresponding
prediction artifacts are produced and entered in `scoring/scores.json`.
