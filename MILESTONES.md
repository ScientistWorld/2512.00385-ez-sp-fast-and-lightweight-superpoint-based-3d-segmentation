# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-18 04:34] - method_runs
- Compact EZ-SP partition reproduction completed on 16 held-out S3DIS Area 5 rooms with 8192 sampled points per room.
- The implemented transition-embedding sparse convolution and graph merge runs end-to-end and writes standard prediction artifacts.
- A previous zero-regularization compact run scored 83.27 oracle mIoU against a 76.38 matched grid baseline, but paper-faithful `lambda=0.02` validation is pending before claiming `core_claim`.

### [2026-05-18 04:43] - method_runs
- Audited continuation artifacts and found `scoring/scores.json` still reflects the earlier zero-regularization compact run.
- Added run provenance fields to `partition_stats.json` and configured the next job to delete stale prediction folders before rerunning the paper's `lambda=0.02` merge setting.
- Structural validation and syntax checks pass; submitting a clean GPU test job to regenerate method and matched-baseline scores.

### [2026-05-18 05:13] - method_runs
- Job `a9cc934f-d51` completed with the paper's `lambda=0.02` setting and regenerated fresh artifacts.
- The normalized-feature compact path scored 51.33 oracle mIoU versus 29.52 for a dynamically matched grid baseline, showing a learned-partition advantage but far below the earlier broad compact run.
- Audit of the official EZ-SP transform found no L2 normalization before contour-prior partitioning, so the compact path now uses raw CNN features and will rerun the paper regularization with convergence-style merging.

### [2026-05-18 05:31] - core_claim_plus
- Job `531aa673-818` completed with raw CNN features, paper `lambda=0.02`, and convergence-style contour-prior merging.
- EZ-SP scored 87.05 oracle mIoU on 16 held-out S3DIS Area 5 rooms with 0.062M parameters; a dynamically matched 832-superpoint grid baseline scored 76.45.
- This restores the learned lightweight superpoint-partition claim on a broader compact held-out subset. The next job expands the same setting to all 68 Area 5 rooms.

### [2026-05-18 05:47] - core_claim_plus
- Job `d313f8e5-439` expanded the same raw-feature, `lambda=0.02` compact reproduction to all 68 S3DIS Area 5 rooms.
- EZ-SP scored 83.27 oracle mIoU over 557,056 sampled points with a mean of 823 superpoints per room; the dynamically matched grid baseline scored 77.40.
- The packaged environment now demonstrates the core learned-superpoint claim on the full held-out Area 5 room set available in the compact protocol.

### [2026-05-18 06:34] - core_claim_plus
- Audited the final packaging and found `scripts/run.sh` had become post-hoc only, which would not regenerate gitignored prediction arrays on a fresh clone.
- Restored `scripts/run.sh` as a self-contained compact reproduction job: prepare S3DIS, train EZ-SP-lite, regenerate Area 5 partitions, dynamically match the grid baseline, and run full/train/test evaluators.
- Replaced the optional train/test slice pseudo-random selection with a deterministic hash split so validation recognizes those evaluators as artifact readers.

### [2026-05-18 06:50] - core_claim_plus
- Final verification confirmed `python validate.py --compare` passes, `scripts/download.sh` uses a verified public S3DIS URL, and no committed method/eval/script code references `shared/`.
- Cleaned method-agnostic briefing and scoring documentation so from-scratch scientist agents see the problem and metrics without implementation details.
- Confirmed the latest CPU smoke job refreshed train/test slice scores, while the full compact Area 5 result remains backed by completed GPU job `d313f8e5-439`.

### [2026-12-09] - core_claim_plus (hardening, final iteration)
- Rebuilt the gym around the paper's partition protocol (Fig. 4 / 5a): the full S3DIS Area 5 at the 3 cm grid, with oracle mIoU at three fixed superpoint budgets (1 per 1080, 360 and 120 voxels). An evaluator-owned hidden test recomputes everything from the submitted ids.
- The reference is now the paper/official config (`method/ezsp/`: 58,112-param sparse CNN on colour, 4500 steps of four 7 m crops, λ = 0.02, hierarchical levels). It scores 80.14 / 90.00 / 94.25 (coarse / mid / fine) against 49.47 / 63.79 / 78.46 for the voxelization baseline. The fine level matches the paper's Fig. 4 value of 93.9.
- The paper's ablation A (handcrafted features instead of the learned embedding) is lower: 79.97 / 88.49 / 92.54. A variant that also gives the CNN geometric descriptors is higher: 81.22 / 90.79 / 94.53.
- Seed 0 reruns bit-identically. All red-team shortcuts now score 0 or exactly their honest value. See HARDENING.md.

## Stop Justification
- Completed at milestone `core_claim_plus`.
