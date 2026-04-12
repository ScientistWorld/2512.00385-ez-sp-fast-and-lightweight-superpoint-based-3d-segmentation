# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-12 18:36] - none
- Read the paper thoroughly — EZ-SP: GPU-accelerated superpoint partitioning for 3D semantic segmentation
- Key claim: S3DIS 6-fold mIoU of 76.1 with 400k parameters, 72x faster than SOTA
- Previous agent tried 10 container builds, all failed due to Docker Hub rate limiting
- Fixed container.def to use ghcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04 (GHCR instead of Docker Hub)
- Fixed setup.sh separation (was incorrectly merged into container.def)
- Downloaded S3DIS dataset (5.15 GB) from HuggingFace mirror (cminst/S3DIS)
- Verified zip is valid with all 6 areas and alignment files
- Set up symlink: /home/user/method/superpoint_transformer/data/s3dis -> /home/user/data/s3dis
- Local dependencies: FRNN and torchsparse cloned, torch-graph-components on PyPI
- Submitting first test build to verify container works
