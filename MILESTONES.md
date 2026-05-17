# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-05-17 23:39] - none
- Read the paper and identified the core EZ-SP algorithm: sparse CNN point embeddings trained with edge-affinity loss, followed by GPU greedy contour-prior superpoint partitioning.
- Located the official implementation in `method/superpoint_transformer` and prepared a one-GPU S3DIS mini smoke job that runs the official partition training pipeline.
- Fixed the container/setup path for CUDA extension builds and removed the evaluator's dependency on `method/`.
