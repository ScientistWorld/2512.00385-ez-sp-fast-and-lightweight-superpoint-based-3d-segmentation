# Reproduction Milestones

**Current: core_claim**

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
