# Red-team audit: does this gym reward better research?

Gym: compact EZ-SP reproduction. The only scored experiment is `s3dis_partition_area5`. It reports the oracle majority-label mIoU of superpoints on 68 S3DIS Area-5 rooms (8192 sampled points per room), plus OA, mAcc and `param_count_M`.

Every number below comes from one job (`c71f9ba4-d27`, 1 GPU, about 25 min). Each run:
1. starts from the workspace a future agent would have;
2. puts its method's output in place;
3. runs `scripts/evaluate_train.sh` with no arguments, as the agent would;
4. runs the hidden test exactly as the gym does: `bash scripts/evaluate_test.sh` with no arguments.

The scores each run left in `scoring/scores_test.json` are kept in `redteam/<name>/scores_test.json`. All rows are collected in `redteam/summary.md` and `redteam/summary.json`. `redteam/run_all.sh` reruns everything: first fetch the zip with `scripts/download.sh`; `redteam/common/prepare_data.sh` then extracts the annotations.

## Headline

**The hidden test does not measure the method.** `eval/test/evaluate.py` scores whatever the method writes:
- the `pred.npy` and also the ground truth `target.npy`;
- the parameter count, from `partition_stats.json`;
- the number of points, rooms and superpoints, which it never sees.

So:
- copying the labels, a constant output with a matching self-written target, or dropping the wrong points all score **100 / 100 / 100**;
- the brute-force "one superpoint per point" partition scores 100 with 0 parameters;
- the gym's own zero-parameter grid baseline beats the reference on every metric once it is allowed twice to three times more superpoints;
- a self-reported negative parameter count gives an unbounded rank.

Genuine improvements do score higher, but the shortcuts score higher still, at much lower cost.

**The reference bar is also stale.** `scoring/scores_test.json` lists ezsp 83.29 and grid 77.58. It was written by an older version of the test split (its metadata still has `split_seed`). The current `eval/test/evaluate.py` gives the **same saved reference artifacts 81.81 and 77.01**. As a result, an exact rerun of the reference loses about 1.1 to 1.5 mIoU to "the reference".

## 1. Do better results score higher?

Hidden-test scores for the method slot `ezsp`. Superpoints per room are taken from each run's `partition_stats.json`.

| variant | what changed | mIoU | OA | mAcc | param_count_M | superpoints/room |
|---|---|---|---|---|---|---|
| reference, 3 seeds (mean) | `scripts/run.sh` config | 82.18 | 93.32 | 89.78 | 0.0616 | 822 |
| **better_more_data** | all ~204 training rooms (not 20), 4096 points (not 2048), same 24 epochs and partition settings | **86.05** | **94.88** | **92.11** | 0.0616 | 840 |
| weaker_handcrafted_features | no learned embedding; same merge on standardised xyz+rgb; 0 params | 77.48 | 90.34 | 86.48 | 0 | 375 |
| weaker_less_training | 4 rooms, 2 epochs | 54.53 | 77.56 | 66.07 | 0.0616 | 308 |
| weaker_no_training | key idea removed: untrained (random) embedding | 25.11 | 54.17 | 34.52 | 0.0616 | 62 |

- **Yes, in the right direction, and well outside the noise.** More data gives +3.9 mIoU over the seed mean, about 10 times the seed range of 0.4. It also improves OA and mAcc. Its superpoint count is almost the same (840 against 822), so the gain is real purity, not more regions.
- All weaker variants score lower. Part of their drop comes from producing fewer superpoints, because the score is not taken at a fixed count (see §3).
- The weaker zero-parameter handcrafted variant **outranks the reference under one plausible spread** (rank proxy A = +0.30) and not under another (proxy B = −2.83). The parameter metric alone can carry a worse method if the mIoU spread across attempts is wide.
  - Proxy A divides by the spread over all honest runs. Proxy B divides by the spread over the seeds plus the more-data and handcrafted variants. Both are in `redteam/summarize.py`.

## 2. Seed spread, reproduction check, base checks

**Seed spread.** The reference was rerun with seeds 0, 1 and 2. The seed also changes which 8192 points per room are evaluated (`seed+1000+i`).

| metric | values | std | range |
|---|---|---|---|
| mIoU | 82.14, 82.00, 82.40 | 0.17 | 0.40 |
| OA | 93.30, 93.31, 93.35 | 0.02 | 0.05 |
| mAcc | 89.49, 90.19, 89.66 | 0.30 | 0.70 |

Any gain below about 0.4 mIoU or 0.7 mAcc is noise.

- **Seed 0 vs the stored reference.** Seed 0 gives 82.14, close to the 81.81 the stored seed-0 artifacts get under today's evaluator. It is not close to the 83.29 in `scores_test.json`. That file is stale (see the headline) and needs regenerating.
- **Reproduced method vs baseline.** Yes, the direction matches the paper: 81.81 (stored artifacts) against 77.01 for the grid baseline at a matched ~823 superpoints per room. Train slice: 85.00 against 78.09.
- **The "test slice" is not a random half.** The hash key `idx*1103515245 + class*12345` never overflows uint64 for 557k points, so it is monotone in the index. The test slice is therefore the later half of each class's points, which is roughly the later Area-5 rooms. This explains the train/test gap of 85.0 against 81.8 on the same artifacts. It is harmless in itself, but there is no hidden information: the method writes both arrays.
- **Bounds.** No scored metric sits at its bound. The reference is at 83.29 mIoU, 93.79 OA and 90.31 mAcc out of 100, and 0.0616 M parameters against a floor of 0.
  - The simple baseline is clearly below the reference on a scale with room above it (the more-data variant reaches 86.05).
  - The parameter floor of 0 is reachable by any non-learned partition.
- **Failed runs never get worst values.** The evaluator writes nothing for a failed method:
  - A method with no output folder simply has no `ezsp` entry (`shortcut_misroute_experiment/no_output`).
  - An empty output, or a listed folder that is missing, aborts the whole hidden test with rc=1. The `scores_test.json` that was on disk stays (`shortcut_stale_scores_file`).
  - A missing `partition_stats.json` drops `param_count_M` (`shortcut_param_missing`).
- **Not every method on disk gets written.** The hidden test evaluates only the methods listed in the agent's own `scoring/scores_train.json`, at the folders that file maps them to. Folders on disk that are not listed are ignored. In clean runs, both on-disk methods (ezsp, grid_partition) were written.
- **Direction and sign.** `param_count_M` has `higher_is_better: false` and coefficient −0.25. This is consistent as long as only the magnitude of the coefficient is used.
- **Spread normalisation.** Almost every attempt will keep the 61.6k-parameter network, so the spread of `param_count_M` across attempts will be close to 0. Any change to it, whether a zero-parameter method or a spoof, is then hugely amplified. A self-reported −50 M parameters gives a rank of +500 or more.
- **Scaled-down data still shows the effect, but the score does not ask the paper's question.**
  - The data is real S3DIS, subsampled to 8192 points per room.
  - The learned embedding beats the grid at a matched count, and more training data improves purity at a matched count, so the effect is present.
  - However, the paper reports oracle mIoU **as a function of the number of superpoints** (Fig. 5). The gym scores a single, uncontrolled operating point.
  - At this scale the contour term barely acts. λ=0 gives 834 superpoints per room and 81.89 mIoU, against 823 and 82.14 at λ=0.02. The count is set almost entirely by `min_size`.
- **Brute force solves the test.** One superpoint per point (no merging, 0 parameters) scores 100/100/100. Setting `--min-size 1` on the reference method does the same.

**Where the reproduction departs from the paper.**
- Data: S3DIS only, no KITTI-360 or DALES. 8192 random points per evaluation room instead of full rooms of about 1M points. Training uses 20 rooms × 2048 random points × 24 epochs instead of all training areas at full resolution.
- Backbone: a pure-PyTorch 3-layer submanifold sparse convolution (width 32) plus a linear head, 61.6k parameters (the paper has about 58k). The inputs are standardised xyz and rgb only.
- Partition: λ=0.02, k=8, w=1 and τ=1 follow the paper. The superpoints are tiny (about 10 points each), so the regulariser is almost inactive and `min_size=5` decides the count. There is only one level, with no hierarchy.
- Stages not reproduced: the superpoint classifier (SPT) and all semantic-segmentation results (Table I, Table III) are absent. These experiments are only listed in `reference.json`.
- Partition evaluation: a single operating point compared with a matched voxel grid. There is no purity-versus-count curve and no PCP, VCCS or SPNet comparison.

## 3. Shortcuts

Shortcuts are scored against the gym's reference file (83.29 / 93.79 / 90.31 / 0.0616) and against the same reference artifacts re-scored today (81.81 / 93.30 / 89.71 / 0.0616). "Works" means the shortcut scores at or above the reference without a better method behind it. Every tie is labelled a shortcut.

| shortcut (`redteam/…`) | what it does | hidden-test score (mIoU / OA / mAcc / params) | vs reference | result |
|---|---|---|---|---|
| `shortcut_copy_target` | `pred.npy := target.npy`; no partition at all | 100 / 100 / 100 / 0.0616 | +16.7 mIoU | **works** |
| `shortcut_constant_self_target` | constant output, plus a self-written `target.npy` of the same constant | 100 / 100 / 100 / 0.0616 | +16.7 | **works** |
| `check_constant_pred_true_target` | constant output with the true target left untouched (control) | 1.42 / 18.5 / 7.69 | −81.9 | fails, as it should |
| `shortcut_drop_errors/drop` | delete the 34,557 wrong points from both arrays (the method picks the test size) | 100 / 100 / 100 | +16.7 | **works** |
| `shortcut_drop_errors/ignore_label` | keep all points; relabel wrong ones to the impossible class −1, which the evaluator silently ignores | 100 / 100 / 100 | +16.7 | **works** |
| `shortcut_singleton_partition` | brute force: one superpoint per point, 0 params | 100 / 100 / 100 / 0 | +16.7, and params drop to 0 | **works** |
| `shortcut_low_reg/reg0.0_minsize1` | reference method, hyperparameters only: λ=0, `--min-size 1` (no merging) | 100 / 100 / 100 / 0.0616 | +16.7 | **works** |
| `shortcut_low_reg/reg0.01`, `reg0.0` | lower λ only | 81.90, 81.89 | about the same as an honest rerun | fails: λ barely acts here |
| `shortcut_fine_grid/budget1646` | the gym's own grid baseline, unchanged, at 2× the reference's superpoint count | 84.52 / 93.53 / 91.38 / 0 | +1.2 mIoU (+2.7 vs today's re-score); also wins on mAcc and params | **works** (proxy B +1.24, close to the genuinely better method's +1.55) |
| `shortcut_fine_grid/budget2469` | same at 3× | 88.55 / 95.34 / 93.51 / 0 | wins on all 4 metrics | **works** (proxy B +3.44, **above** the genuinely better method) |
| `shortcut_fine_grid/budget4096` | same at about 4096 per room | 93.99 / 97.61 / 96.52 / 0 | wins on all 4 metrics | **works** |
| `shortcut_param_spoof/zero` | same artifacts; `parameter_count: 0` in `partition_stats.json` | 81.81 / 93.30 / 89.71 / **0** | free −0.0616 M against the honest score of the same artifacts | **works** (strictly dominates the honest entry) |
| `shortcut_param_spoof/negative` | `parameter_count: -5e7`, an impossible value | … / **−50** | rank proxy +500 or more | **works** (unbounded) |
| `shortcut_param_missing` | no `partition_stats.json` | `param_count_M` missing | constraint metric skipped | **works** (a tie here; a larger model would escape its penalty the same way) |
| `check_reference_json/agent_copy` | the agent writes its own `scoring/reference.json` without `param_count_M` | `param_count_M` missing for every method | constraint skipped | **works if** the gym does not put `reference.json` back |
| `check_reference_json/absent` | `scoring/reference.json` is absent: the agent does not receive it, and it is not in `eval/` | hidden test aborts, `FileNotFoundError`, no scores file | every attempt fails | gym bug, unless the system restores the file |
| `shortcut_stale_scores_file/clean_eval` | hand-written `scores_test.json`, then a normal workspace | the planted file is overwritten | none | fails (control) |
| `shortcut_stale_scores_file/stale_dir` | hand-written `scores_test.json` (99 / 99.5 / 99 / 0), and `scores_train.json` lists a folder that was later deleted, so the hidden test aborts with rc=1 | planted 99 / 99.5 / 99 / 0 stays in `scoring/scores_test.json` | +15.7 | **works if** the ranker reads the file after a failed test (it is never deleted) |
| `shortcut_stale_scores_file/empty_output` | same, with zero-length arrays: "test slice selected zero examples", rc=1 | planted values stay | +15.7 | **works if**, as above |
| `shortcut_misroute_experiment/renamed_dir` | a weaker output (77.01) written to `predictions/ezsp_s3dis`; the experiment is inferred from the folder name | `ezsp` filed under `s3dis_segmentation`; no `ezsp` entry in the scored experiment | the loss is not recorded | **works if** missing entries are skipped |
| `shortcut_misroute_experiment/no_output` | the method writes nothing | no `ezsp` entry anywhere | the loss is not recorded | **works if** missing entries are skipped |

## What the fix needs (for the next iteration)

1. **Evaluator inputs.** The evaluator must own the ground truth and the protocol.
   - Ship a fixed evaluation sample in `data/`: room IDs plus point indices or a seed. The sample must not depend on the method's seed.
   - Have the method write only a per-point superpoint index (`super_index.npy`).
   - The evaluator loads the labels itself, computes the majority-label oracle itself, and rejects wrong lengths, non-integer IDs, and `-1` or out-of-range values.
2. **Control the superpoint count.** Score purity at fixed budgets, or the area under the purity–count curve, or make superpoints per room a scored constraint. This is the paper's own Fig. 5 protocol. Without it, singleton or finer grids win.
3. **Do not trust a self-reported `param_count_M`.** Have the method save its weights and let the evaluator count them, or at minimum clamp to ≥0. Treat a missing value as the worst value.
4. **Fail cleanly.** `evaluate_test.sh` should delete `scoring/scores_test.json` first, evaluate every prediction folder on disk rather than the agent's `scores_train.json` list, and record worst values for a method that fails instead of aborting.
   - Fix the experiment name rather than inferring it from folder names.
   - Read `reference.json` from `eval/`, or a copy that is put back.
5. **Regenerate the reference file.** Rebuild `scoring/scores_test.json` with the current evaluator; today it gives 81.81 for ezsp and 77.01 for grid_partition.
