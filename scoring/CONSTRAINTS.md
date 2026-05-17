# Scientist Constraints

## Model Budget
Submissions must stay in the lightweight 3D segmentation regime measured by
`param_count_M`. For S3DIS experiments, the parameter count must not exceed the
paper method's budget recorded in `scoring/reference.json`. Larger point-cloud
backbones, ensembles, or cascades that improve accuracy by adding substantial
capacity are out of scope.

## Data
S3DIS submissions must use the official S3DIS train/test folds. Area 5 must be
held out for `s3dis_area5`; six-fold results must use the six official area
folds. KITTI-360 and DALES submissions must use the splits named in
`reference.json`. No additional labeled point-cloud datasets may be mixed into
training for these benchmark entries.

## Evaluation Protocol
Scores must be produced by `scripts/evaluate.sh` from prediction artifacts. The
evaluation code must not retrain, regenerate predictions, or import from
`method/`. Prediction and target preprocessing must match the dataset loader
used during training.

## Resource Scaling
A scientist may change optimization details or improve the segmentation
procedure, but may not report gains obtained by increasing the parameter budget,
using external labels, changing the held-out splits, or ensembling multiple
independently trained models.

## Compliance Checklist
- [ ] S3DIS Area 5 is not used for training or validation in `s3dis_area5`
- [ ] Six-fold S3DIS results use the official six held-out area folds
- [ ] `param_count_M` is reported for S3DIS entries and stays within the target budget
- [ ] No extra labeled point-cloud datasets are used for benchmark training
- [ ] Scores come from saved predictions evaluated by `scripts/evaluate.sh`
- [ ] `eval/` remains independent of `method/`
