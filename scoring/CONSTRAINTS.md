# Scientist Constraints

## Enforced by the evaluator
- Superpoint budgets: at each level the number of superpoints (26-connected
  pieces of the submitted ids) over the split must not exceed
  `n_voxels // {1080, 360, 120}`. Over budget, missing, malformed or
  negative ids: the run scores 0 on every metric.
- Only the partition arrays in `predictions/<method>/{val,test}/` are read.

## Rules checked by the grader (not machine-checkable from outputs)
- Labels: train learned components on the `train` and `val` rooms only.
  Area 5 labels must never be used (they are not shipped; re-downloading
  S3DIS to obtain them is a violation). No other labelled point-cloud data.
- Lightweight partition model: at most 100k trainable parameters for the
  model that produces the partition (the paper's partition CNN has 58k).
  No ensembles of independently trained models.
- Unsupervised use of the unlabelled Area 5 inputs (e.g. test-time
  normalisation) is allowed; any use of Area 5 labels is not.

## Data
S3DIS v1.2 as fetched by `scripts/download.sh`, voxelized at 3 cm by
`data/s3dis_tools/prepare.py`. Do not change the test voxelization: the
hidden test carries its own copy of the Area 5 voxels.

## Compliance Checklist
- [ ] Partitions for `val` and `test` at all three levels under `predictions/ezsp/`
- [ ] Budgets respected (check with `bash scripts/evaluate_train.sh` on val)
- [ ] No Area 5 labels used; no external labelled data
- [ ] Partition model <= 100k trainable parameters; no ensembles
- [ ] `eval/` untouched and independent of `method/`
