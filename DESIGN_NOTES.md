> **Note (2026-12-09):** this file describes the gym before the final hardening iteration, which used the compact `ezsp_lite` path and 8192 sampled points per room. The current gym is described in HARDENING.md, `briefing/` and `scoring/`.

# Design Notes

## Checks Performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked that both split evaluators read prediction artifacts from disk and do not import from `method/`, so the split remains method-agnostic and future methods can be scored through the same artifact interface.
- Grepped for cross-imports between `eval/train/` and `eval/test/`; only explanatory docstring references and the expected script entry-point paths were present.
- Checked `scoring/reference.json` for paper-agreement metrics and missing metric fields.
- Ran static syntax checks with `bash -n` on both split scripts.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.

## Changes Made

- Removed hardware-sensitive timing/throughput options from the train/test split harness. Wall-clock or machine-dependent throughput should not influence future agent ranking.
- Removed `inference_time_s` from active train/test reference metrics and from method result entries in `scoring/reference.json`.
- Added required `description` fields to every metric in `scoring/reference.json`.
- Added `OA` and `mAcc` as declared metrics across the segmentation and ablation experiments already supported by the split evaluators. This makes shortcut tuning against `mIoU` alone less reliable by also checking broad point correctness and per-class balance.
- Kept `param_count_M` as the machine-independent lightweight constraint metric where the paper's claim depends on compactness.

## Runtime Concerns For Next Iteration

- The train/test split is a deterministic label-stratified point split over already-written prediction artifacts. It should expose methods that overfit the visible mask, but it does not create a new scene-level or domain-level holdout.
- The split evaluators assume prediction arrays and target arrays are aligned and shaped identically after loading. The runner should watch for HDF5 outputs where the selected semantic prediction level does not match the intended target level.
- `OA` and `mAcc` are now declared for several experiments even though the existing paper result table only reports `mIoU`; future score files should contain these metrics because the split evaluators compute them from artifacts.
