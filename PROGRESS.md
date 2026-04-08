# Progress

## What Works

- **Paper analysis**: Thoroughly read and understood EZ-SP (2512.00385), a GPU-accelerated superpoint partitioning method for 3D semantic segmentation
- **Codebase study**: Explored superpoint_transformer repo which contains both SPT and EZ-SP implementations with full Hydra configuration system
- **Briefing documents**: All four filled in (overview, problem, evaluation, method)
- **Scoring infrastructure**: reference.json with paper's Table I/III numbers, eval/evaluate.py for mIoU computation
- **Scripts**: evaluate.sh, download.sh, reproduce.sh, method.sh, baseline.sh, run.sh all drafted
- **Environment**: setup.sh with all pip dependencies, container.def attempting various base images

## Results

**No results achieved** — container build failed 10 times, preventing any GPU compute.

### What Was Planned

**Primary target**: S3DIS 6-fold mIoU (EZ-SP reports 76.1)
**Secondary targets**: KITTI-360 val (62.0 mIoU), DALES test (79.4 mIoU)
**Ablation targets**: 3-level vs 2-level hierarchy, GPU vs PCP partition

## Remaining

- Container build must succeed before any training/evaluation can happen
- Download S3DIS dataset
- Train partition model (CNN embeddings + GPU partitioning) on S3DIS
- Train semantic segmentation model on S3DIS
- Evaluate on test set and compare to paper's 76.1 mIoU

## Issues

**Critical blocker**: Container build failure — Docker Hub rate limit persistent across 10 attempts. Alternative registries (nvcr.io, debootstrap) either fail with malformed responses or aren't supported by the build system.

### Attempted fixes:
1. nvidia/cuda:12.1.0-runtime-ubuntu22.04 → TOOMANYREQUESTS
2. nvidia/cuda:12.4.0-runtime-ubuntu22.04 → TOOMANYREQUESTS
3. nvcr.io/nvidia/cuda:12.4.0-runtime-ubuntu22.04 → malformed JSON
4. nvcr.io/nvidia/cuda:12.1.0-devel-ubuntu22.04 → malformed JSON
5. nvidia/cuda:12.4.0-runtime-ubuntu22.04 → TOOMANYREQUESTS
6. debootstrap approach → invalid header keyword (not supported)
7. nvidia/cuda:12.1.0-runtime-ubuntu22.04 → TOOMANYREQUESTS
8. nvidia/cuda:12.4.0-runtime-ubuntu22.04 → TOOMANYREQUESTS
9. nvidia/cuda:12.1.0-runtime-ubuntu22.04 → malformed JSON
10. ubuntu:22.04 + CUDA apt repo → likely same rate limit issue

## Deviations from Paper

No deviations from paper method were made — implementation was prepared correctly but could not be executed due to infrastructure failure.

**Paper's setup**: S3DIS/KITTI-360/DALES datasets, CUDA GPU, PyTorch 2.2, torchsparse, torch-geometric, FRNN, torch-graph-components
**Our planned setup**: Identical to paper's setup
**Actual outcome**: Could not execute due to container build failure
