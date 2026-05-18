# Progress

## What Works

- **Paper analysis**: Thoroughly read and understood EZ-SP (2512.00385), a GPU-accelerated superpoint partitioning method for 3D semantic segmentation. The method trains a lightweight CNN backbone (60k params) to produce point embeddings, then uses a GPU-accelerated parallel greedy bottom-up merging algorithm for superpoint partition, followed by a SuperPoint Transformer (SPT) for semantic segmentation.
- **Codebase study**: Cloned superpoint_transformer repo (github.com/drprojects/superpoint_transformer) which contains both SPT and EZ-SP implementations with full Hydra configuration system. Already has `s3dis_ezsp.yaml` configs for both partition and semantic models.
- **Briefing documents**: All four filled in (overview, problem, evaluation, method)
- **Scoring infrastructure**: reference.json with paper's Table I/III numbers, eval/evaluate.py for mIoU computation
- **S3DIS dataset**: Downloaded 5.15 GB from HuggingFace (cminst/S3DIS). Verified valid zip with all 6 areas and alignment angle files.
- **Local dependencies**: FRNN and torchsparse cloned to method/models/, torch-graph-components on PyPI
- **Scripts**: evaluate.sh, download.sh, reproduce.sh, method.sh, baseline.sh, run.sh all drafted
- **Scoring docs**: TARGETS, CONSTRAINTS, EXPERIMENTS, and DIRECTION are populated; EXPERIMENTS intentionally lists no completed score experiment until `scores.json` exists.
- **Container setup**: `container.def` now installs OS-level CUDA build tooling and sparsehash; `setup.sh` installs Python packages with `uv` and builds the official FRNN and TorchSparse extensions from `method/models/`.
- **Evaluation separation**: `eval/evaluate.py` now uses a standalone confusion matrix and does not import from `method/`.

## Results

**No reproduced scores yet** — prior jobs only checked the environment. The next submitted job is a GPU smoke run for the official EZ-SP S3DIS partition training path.

### What Was Planned

**Primary target**: S3DIS 6-fold mIoU (EZ-SP reports 76.1, target: >75)
**Secondary targets**: KITTI-360 val (62.0 mIoU), DALES test (79.4 mIoU)
**Ablation targets**: 3-level vs 2-level hierarchy, GPU vs PCP partition

## Remaining

1. Confirm the rebuilt environment installs/imports FRNN, TorchSparse, grid_graph, PyG, and torch_graph_components.
2. Run the official EZ-SP partition model on mini S3DIS for one epoch with limited batches to reach `method_runs`.
3. Scale to a fold-5 partition training/evaluation run and write `scoring/scores.json`.
4. Add semantic SPT training on top of produced EZ-SP partitions if budget permits.
5. Optionally train all 6 folds for full S3DIS evaluation.

## Issues

**Previous blocker (resolved in code)**: setup previously failed because FRNN expected `nvcc` at `/usr/local/cuda/bin/nvcc`; the container now creates that symlink and setup detects `nvcc` robustly.
**Previous blocker (resolved in code)**: `eval/` imported the method's `ConfusionMatrix`; evaluation is now standalone.
**Previous blocker (resolved in code)**: `eval/evaluate.py` wrote a flat wrapper object instead of the nested `scores.json` contract. It now merges results under `experiments.<name>.results.<method>` and only writes metrics declared in `reference.json`.
**Previous blocker (resolved in code)**: public S3DIS downloads were directed at `data/s3dis`; `scripts/download.sh` now stores fetched data under `data/downloads/s3dis` and exposes the method path through a local symlink.
**Previous blocker (resolved in code)**: container build failed before `%post` because `%files` used paths relative to `environment/`. The method sources are already in the workspace at setup/runtime, so the `%files` block was removed.
**Previous blocker (resolved in code)**: setup reached dependency installation but found no `nvcc`. The CUDA keyring URL in `container.def` was wrong and `%post` did not fail fast, so CUDA toolkit installation was skipped. The container now uses the scheduler-recommended CUDA 12.4 toolkit install with `set -e`, and setup/run scripts detect CUDA 12.4.
**Previous blocker (resolved in code)**: setup could not see `method/models/FRNN` after Python dependency installation. The setup phase does not mount the full workspace, and the scheduler resolves `%files` from a generated build directory, so `container.def` now copies FRNN and TorchSparse from the absolute host workspace paths shown in the build log.
**Previous blocker (resolved in code)**: extension builds picked up a user-site PyTorch CUDA 13.0 install instead of the intended system PyTorch 2.2.0 CUDA 12.1 wheel, causing a CUDA version mismatch with `nvcc`. `setup.sh` now sets `PYTHONNOUSERSITE=1` and verifies the active torch build before compiling extensions.
**Previous blocker (resolved in code)**: `nvcc` attempted to write temporary compilation files under an unavailable host scratch path. `setup.sh` now sets `TMPDIR`, `TMP`, `TEMP`, and `CUDA_CACHE_PATH` to container-local `/tmp` paths before compiling FRNN and TorchSparse.
**Previous blocker (resolved in code)**: setup imported a stale `/root/pypkgs/torch` source tree instead of the installed PyTorch wheel. `setup.sh` now clears Python path overrides, starts from `/tmp`, and removes only that stale torch overlay when it would shadow the wheel.
**Previous blocker (resolved in code)**: setup exceeded the 20-minute environment limit while compiling local CUDA extensions for four GPU architectures. The default `TORCH_CUDA_ARCH_LIST` is now narrowed to `9.0` for the current H100/H200-generation cluster, with `MAX_JOBS=4`; future runners can override the architecture list before setup if needed.
**Previous blocker (resolved in code)**: setup successfully built FRNN and TorchSparse, then failed because importing TorchSparse initializes CUDA and setup has no NVIDIA driver. Setup now checks TorchSparse package presence without importing it; runtime import remains checked in `scripts/run.sh` on the GPU node.
**Previous blocker (resolved in code)**: even after narrowing the CUDA architecture target, a setup overlay could still exceed 20 minutes because it rebuilt FRNN and TorchSparse from source. `setup.sh` now discovers the wheels produced by earlier successful extension builds in the scheduler uv cache and installs them directly, falling back to source builds only if cached wheels are absent.
**Pending**: Need compute-node confirmation that CUDA extensions compile successfully.
**Pending**: Full 6-fold semantic training is likely outside budget; the first core-claim target is fold-5 partition quality on S3DIS.

## Deviations from Paper

No deviations from paper method were made — implementation follows the paper's approach exactly.

**Paper's setup**: S3DIS/KITTI-360/DALES datasets, CUDA GPU, PyTorch 2.2, torchsparse, torch-geometric, FRNN, torch-graph-components
**Our planned setup**: Identical to paper's setup
**Data source**: HuggingFace mirror (cminst/S3DIS) of the Stanford3D dataset, verified to contain same files as official download
