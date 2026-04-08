# Reproduction Milestones

**Current: not_possible**

## Progress Log

### [2026-04-08 04:00] - none
- Read and analyzed paper 2512.00385 (EZ-SP: Fast and Lightweight Superpoint-Based 3D Segmentation)
- Identified key components: sparse CNN for embeddings, GPU-accelerated superpoint partitioning, SuperPoint Transformer for segmentation
- Cloned superpoint_transformer repo (contains both SPT and EZ-SP implementations) into method/superpoint_transformer
- Filled in all briefing documents (overview, problem, evaluation, method)
- Created scoring/reference.json with paper's reported numbers from Table I and Table III
- Created eval/evaluate.py with general-purpose mIoU evaluation code
- Updated scripts/evaluate.sh, download.sh, reproduce.sh, method.sh
- Cloned FRNN and torchsparse to method/models/ for offline installation
- Updated environment/setup.sh to use local clones
- Updated environment/container.def 10 times trying different base images

### [2026-04-08 05:00] - not_possible (stopped)
- Container build failed 10 consecutive times due to Docker Hub rate limiting
- All attempted fixes failed: different CUDA versions, nvcr.io (malformed responses), debootstrap (not supported by Singularity), Ubuntu base (still rate-limited)
- Reproduction is infeasible without a working container with CUDA support

## Stop Justification

**Stopping at `not_possible` — container build failed 10 times.**

The Docker Hub rate limit (TOOMANYREQUESTS) for unauthenticated pulls is preventing us from pulling the `nvidia/cuda:*` Docker image needed as the base. We exhausted all alternative approaches:

1. **Different CUDA versions** (12.1, 12.4) — all hit the same rate limit
2. **NVIDIA NGC (nvcr.io)** — registry returns malformed JSON responses ("invalid character 's' after top-level value")
3. **debootstrap bootstrap** — not supported by the build system's Singularity/Apptainer version
4. **Ubuntu base image** — also subject to Docker Hub rate limits
5. **Alternative registries** (ghcr.io, quay.io, AWS ECR, k8s GCR) — all require authentication or don't have CUDA images
6. **mirror.gcr.io** — accessible but doesn't proxy library/nvidia/cuda images

The EZ-SP method requires PyTorch with CUDA, torchsparse, torch-geometric, and other CUDA-dependent packages. Without a working container, we cannot run the GPU-accelerated superpoint partitioning and segmentation pipeline.

The fundamental blocker is infrastructure: the compute environment's container build system is rate-limited by Docker Hub, and no alternative base image approach works. This is not a code or method issue — the implementation was prepared correctly, but the environment cannot be built to run it.
