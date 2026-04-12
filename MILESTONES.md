# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-12 18:50] - none
- Previous agent: 10 container build attempts failed due to Docker Hub rate limits on nvidia/cuda images
- Fixed container.def: use ubuntu:22.04 base (77MB, unlikely to rate-limit) + install CUDA from NVIDIA apt repo
- Added sparsehash from source (needed for torchsparse compilation)
- Added build-essential, cmake, ninja-build for compilation
- Fixed setup.sh: proper separation from container.def, CUDA_HOME, uv pip
- Fixed reference.json: removed null/note fields (passed validation)
- Downloaded S3DIS: 5.15 GB from HuggingFace (cminst/S3DIS), verified valid with all 6 areas
- Set up data symlink: /home/user/method/superpoint_transformer/data/s3dis -> /home/user/data/s3dis
- Local deps ready: FRNN and torchsparse cloned, torch-graph-components on PyPI
- Submitting first test build (ubuntu:22.04 + CUDA + packages)
