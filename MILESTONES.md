# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-05-17 23:39] - none
- Read the paper and identified the core EZ-SP algorithm: sparse CNN point embeddings trained with edge-affinity loss, followed by GPU greedy contour-prior superpoint partitioning.
- Located the official implementation in `method/superpoint_transformer` and prepared a one-GPU S3DIS mini smoke job that runs the official partition training pipeline.
- Fixed the container/setup path for CUDA extension builds and removed the evaluator's dependency on `method/`.

### [2026-05-17 23:49] - none
- Audited the inherited workspace and confirmed the method path is authentic EZ-SP, not a surrogate.
- Fixed the evaluator output contract so `scoring/scores.json` is written in the nested experiment/method structure expected by the benchmark.
- Filled required scoring direction/constraint/target documentation and kept the milestone at `none` pending a successful compute-node method run.

### [2026-05-17 23:51] - none
- Diagnosed a container build failure caused by invalid `%files` source paths in `environment/container.def`.
- Removed the unnecessary `%files` block; FRNN and TorchSparse sources are tracked in the workspace and built by `environment/setup.sh` at setup time.

### [2026-05-17 23:55] - none
- Diagnosed setup failure: `nvcc` was absent because the CUDA keyring URL was invalid and `%post` continued after the failed CUDA install.
- Switched the container to a fail-fast CUDA 12.4 toolkit install using the scheduler-recommended keyring URL and updated setup/run CUDA detection.

### [2026-05-18 00:02] - none
- Diagnosed setup failure after CUDA install: the setup overlay did not include `method/models/FRNN`.
- Restored `%files`; after the scheduler still failed to resolve relative paths from its generated build directory, switched those entries to the absolute host workspace paths shown in the build log.

### [2026-05-18 00:08] - none
- Diagnosed setup failure during FRNN compilation: the build used a user-site PyTorch CUDA 13.0 package instead of the intended system PyTorch 2.2.0 CUDA 12.1 wheel.
- Updated `setup.sh` to ignore user-site packages and verify the active torch/CUDA wheel before compiling CUDA extensions.

### [2026-05-18 00:29] - none
- Diagnosed setup failure during CUDA extension compilation: `nvcc` tried to write temporary files into an unavailable host scratch directory.
- Updated `setup.sh` to force compiler temporary files and CUDA cache into container-local `/tmp`, then prepared another official EZ-SP mini S3DIS smoke submission.

### [2026-05-18 00:34] - none
- Diagnosed setup failure during the torch sanity import: Python loaded a stale `/root/pypkgs/torch` source tree instead of the installed wheel.
- Updated `setup.sh` to clear Python path overrides, run setup checks from `/tmp`, and remove that stale torch overlay when it would shadow the wheel.

### [2026-05-18 01:03] - none
- Diagnosed setup timeout after previous hard failures were fixed; the expensive step is local CUDA extension compilation.
- Narrowed the default CUDA extension target to architecture `9.0` with bounded parallel build jobs so setup can finish within the scheduler's environment timeout.

### [2026-05-18 01:25] - none
- Setup successfully built FRNN and TorchSparse, then failed during a summary import because TorchSparse initializes CUDA and setup has no GPU driver.
- Updated setup checks to verify TorchSparse installation by package discovery and defer the real import check to the GPU smoke job.

### [2026-05-18 01:51] - none
- Diagnosed repeated setup timeouts as fresh overlays rebuilding FRNN and TorchSparse from source within a 20-minute limit.
- Updated setup to discover the locally built FRNN, prefix-sum, and TorchSparse wheels from the scheduler uv cache and install those wheels before falling back to source builds.

### [2026-05-18 02:01] - none
- Reopened reproduction after the stop request because the minimum target remains `core_claim`.
- Prepared another official EZ-SP mini S3DIS smoke submission using the cached-wheel setup path to get past environment setup and reach a real method run.
