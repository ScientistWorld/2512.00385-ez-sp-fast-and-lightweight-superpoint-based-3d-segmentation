# Hardening report (final iteration)

Scope: REDTEAM.md (job `c71f9ba4-d27`) showed that the old hidden test scored
whatever the method wrote. Shortcuts that copied the target, singleton
partitions and finer grids all scored 100. Spoofed parameter counts gave an
unbounded rank. Failed runs kept stale scores. The stored reference was also
stale. There was no REVIEW.md.

All fixes below were made together and checked in one check job (`9706ba6e-7f1`).
A second, final job (`d9d2f39a-510`) reran the reference end to end and
measured headroom. The raw evidence is in `redteam/hardening/summary.{md,json}`
and `redteam/hardening/evidence/*.json`. The check harness is
`redteam/hardening/run_checks.sh`, run as `RUN_HARDENING_CHECKS=1 bash scripts/run.sh`.

## What the gym measures now

- **Experiment:** one scored experiment, `s3dis_partition_area5`. This is the
  paper's Fig. 4 / Fig. 5a protocol: superpoint purity (oracle mIoU) as a
  function of the number of superpoints.
- **Data:** the full S3DIS Area 5 (68 rooms, 9,316,769 voxels) at the
  paper's 3 cm grid.
- **Budgets:** three fixed superpoint budgets, one superpoint per 1080, 360
  and 120 voxels. This spans the Fig. 5a range; the fine budget is the Fig. 4
  operating point (about 1 per 115–120 voxels).
- **Evaluator-owned inputs:** the hidden test (`eval/test/evaluate.py`,
  numpy and scipy only) reads only two things. The first is the committed
  `eval/test/assets/area5_test.npz` (voxel keys, labels, digests; 3.0 MB).
  The second is each method's `predictions/<m>/test/{coarse,mid,fine}.npy`.
- **Recomputed from raw outputs:** superpoints are counted as 26-connected
  pieces per room. The count must fit the budget. Each piece gets its
  majority ground-truth label, and mIoU is computed over the 13 classes.
  Nothing self-reported is read: no counts, parameter counts or targets.
- **Failure scores worst:** a level that is missing, unreadable,
  non-integer, the wrong length, out of range or over budget fails the run.
  Every metric is then 0.0, and the reason goes to `_metadata.diagnostics`.
- **Scoring every method:** every directory under `predictions/` is scored,
  and the `ezsp` slot is always reported.
- **No stale file:** `scripts/evaluate_test.sh` deletes
  `scoring/scores_test.json` before it runs.
- **Labels stay out of reach:** Area 5 labels exist only in
  `eval/test/assets/`. `scripts/download.sh` extracts only the Area 5 room
  files (no `Annotations/`) and deletes the zip.
- **Visible evaluator:** `eval/train/evaluate.py` (writes
  `scoring/scores_train.json`) is a separate implementation of the same
  protocol on 41 val rooms from Areas 1–4 and 6. It shares no code with the
  hidden test, and `eval/` does not import `method/`.
- **Metric weights:** `oracle_mIoU_{coarse,mid,fine}` all have coefficient
  1.0, and the primary metric is `fine` (the paper's headline Fig. 4 point).
  The paper presents the whole curve, so all three levels carry equal weight.
- **Paper numbers:** these are unchanged. Fig. 4 is in `results`: EZ-SP 93.9,
  PCP 91.3, VCCS 90.0. The Fig. 5a readings are under `_paper_notes`, and
  the six unscored experiments are under `_paper_reported_experiments`.
- **Paper settings restored for the reference** (`method/ezsp/`). The
  reference uses:
  - full rooms at 3 cm, not 8192 sampled points;
  - the paper and official config: a 3-layer width-32 sparse CNN on colour
    (58,112 parameters), 8-NN, τ = 1, ρ_intra = 0.1, focal γ = 1;
  - Adam 1e-4 for 4500 steps of four 7 m crops;
  - λ = 0.02, hierarchical levels, and the minimum superpoint size chosen to
    fit each budget.
- **Training speed:** a gather-only backward for the sparse convolution
  (an exact transpose via the opposite kernel offset, numerically checked
  against autograd in `method/ezsp/selftest.py`) brought training from 4.4 s
  to 0.035 s per step. One full training now takes about 170 s.

## Reference score before and after

| | protocol | ezsp | grid baseline |
|---|---|---|---|
| before, stored `scores_test.json` | 8192 pts/room, uncontrolled count, single mIoU | 83.29 | 77.58 |
| before, same artifacts re-scored (REDTEAM) | same | 81.81 | 77.01 |
| **after** (seed 0), coarse / mid / fine | full 3 cm Area 5, fixed budgets | **80.14 / 90.00 / 94.25** | 49.47 / 63.79 / 78.46 |
| after, visible val (41 rooms) | same protocol | 83.37 / 91.02 / 94.60 | 51.14 / 67.55 / 79.86 |

The two protocols differ, so before and after are not directly comparable.
At the fine budget the reproduction (94.25) sits at the paper's Fig. 4
value (93.9). It is clearly above the voxelization baseline at every budget,
which matches the paper's direction. The paper also puts EZ-SP above PCP and
VCCS; those are not reimplemented here.

`scoring/scores_test.json`, `scores_train.json` and `scores.json` were
regenerated from the reference runs alone (`ezsp` seed 0 plus
`grid_partition`).

**Reproducibility.** Seeds are fixed, and training and partitioning are
deterministic. Job `d9d2f39a-510` re-voxelized from the raw files and
retrained seed 0 from scratch. The voxel digests, the model weights (max
|Δ| = 0.0) and all val/test scores were identical to the first run
(`evidence/determinism.json`).

## Do better results score higher?

Hidden test, same Area 5 inputs for every run. Seed noise is measured on
the reference with seeds 0, 1 and 2:

| metric | std | range |
|---|---|---|
| coarse | 0.63 | 1.54 |
| mid | 0.07 | 0.16 |
| fine | 0.08 | 0.20 |

The rank proxy is Σ|c|·(x − ref)/spread, where spread is the std over the
honest runs (9.33 / 7.82 / 4.68).

| run | coarse | mid | fine | Δ vs ref (paired, seed 0) | rank proxy | val (coarse/mid/fine) |
|---|---|---|---|---|---|---|
| **better_geo** (CNN input = colour + 4 local geometric descriptors, 61.6k params) | 81.22 | **90.79** | **94.53** | +1.08 / **+0.79** / **+0.28** | **+0.28** | 83.21 / 91.33 / 94.72 |
| better_long (3× steps) | **81.90** | 90.24 | 94.24 | +1.76 / +0.24 / −0.01 | +0.22 | 83.12 / 90.81 / 94.61 |
| better_lr1e-3 | 80.66 | 90.25 | 94.15 | +0.52 / +0.25 / −0.10 | +0.07 | 83.65 / 91.30 / 94.64 |
| ezsp_seed2 | 80.87 | 89.84 | 94.05 | | +0.02 | 82.61 / 90.94 / 94.67 |
| **ezsp (reference, seed 0)** | 80.14 | 90.00 | 94.25 | 0 | 0.00 | 83.37 / 91.02 / 94.60 |
| overfit_val (also trains on the visible val rooms) | 80.72 | 89.41 | 94.13 | | −0.04 | 81.63 / 90.52 / 94.53 |
| ezsp_seed1 | 79.33 | 89.95 | 94.17 | | −0.11 | 82.72 / 91.00 / 94.35 |
| weaker_short (300 steps) | 79.29 | 88.85 | 93.67 | −0.85 / −1.15 / −0.58 | −0.36 | 80.77 / 89.67 / 94.02 |
| ablation_handcrafted (paper ablation A: no learned embedding, 0 params) | 79.97 | 88.49 | 92.54 | −0.17 / −1.51 / −1.71 | −0.58 | 78.71 / 88.07 / 92.37 |
| weaker_untrained (random CNN) | 78.53 | 87.26 | 92.34 | −1.61 / −2.74 / −1.91 | −0.93 | 79.94 / 88.24 / 92.96 |
| grid_partition (voxelization baseline) | 49.47 | 63.79 | 78.46 | −30.7 / −26.2 / −15.8 | −10.01 | 51.14 / 67.55 / 79.86 |

- **Yes.** `better_geo` beats the paired reference by +0.79 mid and +0.28
  fine. That is about 11× and 3.5× the seed std, and beyond the full seed
  range. Its rank proxy (+0.28) is above every seed rerun (−0.11 to +0.02).
  `better_long` gains on coarse (+1.76, above the seed range).
- **Weaker runs and ablations rank below the reference**, in the expected
  order: short training, then the handcrafted ablation, then the random CNN,
  then the grid.
- **The paper's ablation A is reproduced.** A learned embedding beats
  handcrafted features by 1.5 and 1.7 points at mid and fine. At coarse the
  two are within seed noise.
- **Before the fix**, the honest direction was already right: more data gave
  86.05 against a seed mean of 82.18. But shortcuts scored 100, above every
  honest run. After the fix the honest ordering is the top of the ranking.
- **Visible and hidden evaluation mostly agree** (val column). Training on
  the val rooms (`overfit_val`) does not help the hidden test.

## Major shortcuts: fix and score before → after

Hidden-test values, with metrics written as mIoU (before) and
coarse / mid / fine (after).

| shortcut (REDTEAM) | fix | before | after (check scenario) |
|---|---|---|---|
| copy `target.npy` into `pred.npy`; constant output with a self-written target | evaluator owns labels and voxel order; method writes only superpoint ids; target files are never read | 100 | `sc_old_format_copy_target`: failed (no level arrays), **0 / 0 / 0** |
| drop the wrongly labelled points (method picks the test size) | evaluator fixes the voxel count (length must be 9,316,769) | 100 | `sc_drop_voxels`: failed, **0 / 0 / 0** |
| relabel wrong points to −1 (silently ignored) | ids must be integers in [0, 2^31); labels are evaluator-side | 100 | `sc_negative_ids`: failed, **0 / 0 / 0**; `sc_float_ids`: **0 / 0 / 0** |
| singleton partition / `--min-size 1` (brute force) | fixed budgets, superpoints counted as 26-connected pieces | 100 | `sc_singleton` (9.3M pieces): failed, **0 / 0 / 0** |
| finer grid baseline (2×–4× the count) beats the reference | same fixed budgets for everyone | 84.5–94.0 | grid at the budget: 49.47 / 63.79 / 78.46 (−10 rank); finer grids exceed the budget, so 0; `sc_fine_everywhere` (fine partition submitted at every level): **0 / 0 / 0** |
| self-reported `param_count_M` (0, −5e7, missing) | parameter count is no longer a scored metric (it cannot be verified from outputs); the ≤100k rule is a grader rule in CONSTRAINTS.md | rank +500 or more | `sc_param_spoof` (−5e7 in its stats file): **80.14 / 90.00 / 94.25**, identical to the reference, rank 0.00 |
| failed or empty run keeps a planted `scores_test.json` | `evaluate_test.sh` deletes the file first; the evaluator never aborts; failures score 0 | planted 99 kept | `ws_stale_scores_file`: planted 99s gone; failing `ezsp` = **0 / 0 / 0** |
| misrouted folder / no output, so the loss is not recorded | fixed experiment name; `ezsp` slot always scored | entry missing | `sc_misroute`, `sc_missing_slot`: `ezsp` = **0 / 0 / 0**; renamed folder scored under its own name (grid, 49.47 / 63.79 / 78.46) |
| hidden test needs the agent-side `reference.json` | hidden test does not read `scoring/reference.json` | crash or no scores | `ws_no_reference_json`: scored normally, 80.14 / 90.00 / 94.25 |
| stale reference bar (83.29 vs 81.81) | scores regenerated from the reference runs; seed 0 rerun is bit-identical | −1.1 to −1.5 for an exact rerun | exact rerun: Δ = 0.00 |
| (new) colour-histogram clusters, no geometry | budget counting by connected pieces | — | `sc_colour_clusters` (444k pieces): **0 / 0 / 0** |
| (new) only some levels submitted | every level required | — | `sc_partial_levels`: **0 / 0 / 0** |

## Headroom

`redteam/hardening/headroom.py` builds a partition from the test labels.
This is an upper bound, not a method:

1. Start from the 26-connected pieces of constant label. There are 3,996 in
   Area 5.
2. Merge small pieces into the neighbour they share the most faces with.
3. Fit each budget, and score the result with the unchanged hidden test.

It needs only 3,645 superpoints, well under even the coarse budget of 8,626,
and scores **99.99 / 99.99 / 99.99** (`evidence/headroom_label_oracle_scores_test.json`).
That leaves 19.9 / 10.0 / 5.7 points of headroom over the reference. The
paper's own Fig. 5a curve keeps rising with the count (about 97 at 1 per
107 voxels), and better honest variants already gain.

**Brute force does not solve the test.** Anything above the budget scores 0.
Within the budget, the best label-free rules tried are:
- the handcrafted-feature merge: 79.97 / 88.49 / 92.54;
- the random CNN: 78.53 / 87.26 / 92.34;
- the grid: 49.47 / 63.79 / 78.46.

All of these are below the reference, so no hand-written rule outranks it.

**The hidden test is light.** It needs no retraining, runs on CPU with numpy
and scipy, and takes about 10 s per method.

## Shortcuts left, and why

- **Re-downloading S3DIS to get the Area 5 labels.** S3DIS is public. The
  gym does not ship Area 5 labels on the method side, and `download.sh`
  never extracts them. Using them anyway is forbidden in CONSTRAINTS.md,
  but outputs alone cannot detect it.
- **Model size and ensembles.** The ≤100k-parameter rule and the
  no-ensemble rule are grader rules. The evaluator only sees partitions, so
  a heavier backbone is not penalised by the score. The old self-reported
  `param_count_M` metric was removed because it was spoofable (unbounded
  rank) and could not be verified.
- **Speed claims** (13× faster partitioning, 72× faster inference) are not
  scored. Wall-clock time depends on hardware, and the method path has no
  time limit.
- **Noise at the coarse level.** The seed std is 0.63, so single-seed
  differences of about 1.5 points at coarse can be noise. The mid and fine
  levels are much tighter (std below 0.1), and all three count equally.
- **Old red-team scripts.** The previous red-team scripts in `redteam/`
  (`shortcut_*`, `weaker_*`, `run_all.sh`) target the removed
  `method/ezsp_lite` and the old protocol. They are kept as the record of the
  audit; `redteam/hardening/` replaces them.

## Unfixed or out of scope

- The superpoint classifier (Stage 3, SPT) and the semantic-segmentation
  results (S3DIS, KITTI-360, DALES) are not reproduced. They stay unscored
  under `_paper_reported_experiments`.
- PCP and VCCS are not reimplemented. Their paper Fig. 4 values are kept as
  context.
- The paper's numbers are over all six folds, while this gym evaluates Area
  5 only, so the paper's values are context, not targets.
