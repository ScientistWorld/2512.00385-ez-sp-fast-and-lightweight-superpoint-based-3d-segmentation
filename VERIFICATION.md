> **Note (2026-12-09):** this file describes the gym before the final hardening iteration, which used the compact `ezsp_lite` path and 8192 sampled points per room. The current gym is described in HARDENING.md, `briefing/` and `scoring/`.

# Verification Report

## Initial Assessment

The workspace started at claimed milestone `core_claim_plus`. The core compact
S3DIS Area 5 partition reproduction is backed by completed GPU job
`d313f8e5-439`, which produced 83.27 oracle mIoU for the reproduced method and
77.40 for the matched grid baseline. A later CPU smoke job refreshed the
train/test slice score files from saved prediction artifacts. The claimed
milestone is justified for the compact partition-stage gym.

## Issues Found

- Minor: one method-agnostic evaluation document still used wording that tied
  the submission artifact too closely to the reproduced method implementation.
- Minor: the locally fetched S3DIS directory lived at `data/s3dis` instead of
  under the gitignored `data/downloads/` area used for fetched external data.
- Minor: `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` removed
  their previous score files before a successful replacement had been written,
  so a local environment missing dependencies could erase valid score artifacts.

## Fixes Applied

- Refined the evaluation wording so it describes the required prediction
  artifact format without exposing method details.
- Moved the local S3DIS checkout to `data/downloads/s3dis` and added a tracked
  `data/s3dis` symlink to keep existing code paths portable while preserving
  the fetched-data boundary.
- Updated the train/test evaluation scripts to write temporary score files and
  atomically replace the previous JSON only after successful completion.
- Verified the S3DIS download URL with `curl -I -L`; it resolves to HTTP 200
  with the expected zip content.
- Ran `python validate.py --compare`; scoring, import separation, artifact-only
  evaluation, train/test independence, and method-key consistency all pass.
- Checked the shell scripts with `bash -n` and confirmed no committed
  method/eval/baseline/script code references `shared/`.
- Kept `MILESTONES.md` and `action.yaml` aligned on `core_claim_plus`.

## Final Judgment

The workspace is ready to serve as a compact research gym. It is suitable for
improve mode and from-scratch mode on the active `s3dis_partition_area5`
experiment: the evaluation reads saved artifacts, the visible/held-out slices
are wired correctly, and the scoring includes both a benefit metric (`mIoU`)
and a capacity constraint (`param_count_M`).

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: compact partition-stage reproduction only; full semantic
  segmentation and other datasets remain reference-only.
