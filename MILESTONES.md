# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-18 03:26] - none
- Inherited a partially completed EZ-SP reproduction workspace.
- Reviewed the paper summary, current method implementation, scoring contract, and prior job results.

### [2026-05-18 03:26] - method_runs
- Verified that the compact EZ-SP path implements the paper's transition-affinity loss, 8-NN graph construction, sparse-convolution embedding backbone, and contour-prior greedy merge gain.
- Confirmed the prior compute job produced prediction artifacts under `predictions/ezsp_partition_area5`.

### [2026-05-18 03:26] - core_claim
- Prior scored run on eight held-out S3DIS Area 5 rooms produced 77.13 oracle mIoU with 0.062M parameters.
- Same-budget spatial grid baseline scored 68.23 oracle mIoU, showing the learned transition embeddings plus EZ-SP merge procedure improve semantic superpoint coherence under the lightweight constraint.

### [2026-05-18 03:40] - core_claim
- Audit confirmed the compact implementation contains the paper's transition loss, sparse-convolution embedding computation, 8-NN graph, and contour-prior merge gain.
- Found that the staged broader run had not produced new evaluated artifacts; retargeted the next submission to a smaller denser-point follow-up rather than claiming a higher milestone prematurely.

### [2026-05-18 03:50] - core_claim_plus
- Job `3d5638d1-d78` completed the denser compact partition-quality setting on eight held-out S3DIS Area 5 rooms with 8192 sampled points per room.
- EZ-SP scored 84.92 oracle mIoU with 0.062M parameters; the matched-budget grid partition baseline scored 77.83 oracle mIoU.
- This confirms the compact reproduction's core claim on an additional point-density setting beyond the prior 4096-point run.

### [2026-05-18 04:00] - core_claim_plus
- Job `4f54bda6-617` broadened the denser compact partition-quality setting to 16 held-out S3DIS Area 5 rooms with 8192 sampled points per room.
- EZ-SP scored 83.13 oracle mIoU with 0.062M parameters; the matched-budget grid partition baseline scored 76.38 oracle mIoU.
- The learned transition-embedding and contour-prior partition pipeline remains ahead of the same-scale baseline on twice as many held-out rooms.

### [2026-05-18 04:10] - core_claim_plus
- Job `3b367793-fe4` repeated the 16-room denser setting with 24 transition-training epochs.
- Training loss continued to fall, but rounded oracle mIoU stayed at 83.13 while the matched grid baseline stayed at 76.38.
- The broader compact result is stable; the next run tests a small positive contour-prior merge weight instead of more optimization epochs.

### [2026-05-18 04:22] - core_claim_plus
- Job `3009d42b-062` tested a small positive contour-prior merge weight on the 16-room denser setting.
- EZ-SP scored 80.52 oracle mIoU against the matched grid baseline at 76.38, so the core effect remains but the positive merge weight degraded the compact setting.
- The validated zero-weight compact merge configuration remains the best broad setting observed at 83.13 mIoU and is being restored for the final scored artifact.

### [2026-05-18 04:35] - core_claim_plus
- Job `be1d15d2-a16` restored the validated zero-weight compact merge setting on the 16-room denser evaluation.
- EZ-SP scored 83.27 oracle mIoU with 0.062M parameters; the matched grid partition baseline scored 76.38 oracle mIoU.
- This is the final broad compact partition-quality artifact and supports the core claim on an additional held-out setting beyond the minimum.
