# Evaluation Targets

## Active Target: `s3dis_partition_area5`

This target measures region coherence for held-out S3DIS Area 5 point clouds.
A submission should produce dense point labels from its partition artifacts,
then the evaluator assigns each region its majority ground-truth class and
computes point-level `mIoU`.

- Benefit metric: oracle majority-label `mIoU` reported in the standard `mIoU`
  field; higher is better.
- Constraint metric: `param_count_M`; lower is better and submissions should
  remain in the lightweight model-size regime.
- Current reproduced method key: `ezsp`.
- Current same-scale baseline key: `grid_partition`.

Run the active target with:

```bash
bash scripts/evaluate.sh ezsp --dataset S3DIS --experiment s3dis_partition_area5 --pred-dir predictions/ezsp_partition_area5 --param-count-M 0.062
```

The packaged baseline can be regenerated with:

```bash
bash scripts/baseline.sh grid_partition
```

## Future Extensions

`scoring/reference.json` keeps additional reported experiments for full
semantic segmentation, generalization, and ablation context. They should become
active targets only after prediction artifacts and reusable evaluation coverage
exist for them.
