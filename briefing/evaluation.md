# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocol for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

### Semantic Segmentation Metrics
- **mIoU (mean Intersection over Union)**: Primary metric. Computed per-class as (intersection / union) between predicted and ground-truth point labels, then averaged across all classes. Higher is better.
- **6-Fold mIoU**: Cross-validated mIoU across all 6 areas of S3DIS. This is the primary benchmark.
- **Area 5 mIoU**: Hold-out evaluation on S3DIS Area 5 (a common single-split benchmark).

### Efficiency Metrics
- **Model size**: Number of parameters (lower is better, in millions or thousands).
- **VRAM usage**: Peak GPU memory during inference (lower is better, in MB/GB).
- **Throughput**: Points processed per second (higher is better, in M pts/s).
- **End-to-end inference time**: Time from raw point cloud input to dense predictions.

### Oversegmentation (Partition) Metrics
- **Oracle mIoU**: The mIoU obtained by assigning each superpoint (cluster of points) its majority ground-truth label. This measures partition quality independent of the classifier.
- **Superpoint count**: Number of resulting superpoints (controlled by partition parameters).

## Baselines and Targets

The paper compares against multiple approaches:

**Point/Voxel-based methods** (high accuracy, high compute):
- PointNet++: 56.7 mIoU on S3DIS, 3.0M params, slow
- KPConv: 70.6 mIoU, 14.1M params
- MinkowskiNet: 69.1 mIoU, 37.9M params
- PointNeXt-XL: 74.9 mIoU, 66k params (large model)
- Stratified Transformer: 74.9 mIoU, 8.0M params
- PointTransformer-v3: 77.7 mIoU, 46.2M params (with heavy TTA)

**Superpoint-based methods** (balanced accuracy/efficiency):
- SPG: 62.1 mIoU, 0.28M params, slow partitioning
- SSP: 68.4 mIoU, 0.29M params
- SPNet: 68.7 mIoU, 0.33M params
- SPT: 76.0 mIoU, 0.21M params

**Target**: Achieve ~76 mIoU on S3DIS 6-Fold with < 0.4M parameters and 72x faster inference than PointTransformer-v3.

## Evaluation Protocol

### Datasets
Three large-scale benchmarks are used:
1. **S3DIS**: Indoor 3D scans — 273M points, 13 classes, 6 areas. Evaluated via 6-fold cross-validation and Area 5 hold-out.
2. **KITTI-360**: Mobile mapping LiDAR — 919M points, 15 classes, ~300 scenes with 61 validation scans.
3. **DALES**: Aerial LiDAR — 492M points, 8 classes, 40 scans (12 for evaluation).

All datasets are subsampled on a regular grid (3cm for S3DIS, 10cm for KITTI-360/DALES).

### Evaluation Procedure
1. Train on official training split(s) only (no external data).
2. Evaluate on validation/test splits using mIoU (class-wise, then averaged).
3. Report efficiency metrics (throughput, model size, VRAM) on comparable hardware.
4. For partition quality: compute oracle mIoU at various superpoint counts.
