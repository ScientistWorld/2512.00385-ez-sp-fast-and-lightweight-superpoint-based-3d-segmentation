# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

EZ-SP replaces the CPU-bound, handcrafted superpoint partitioning step used in prior superpoint-based 3D segmentation methods (like Superpoint Transformer) with a learnable, fully GPU-accelerated partitioning algorithm. The method trains a lightweight (<60k parameters) sparse CNN to learn point embeddings that detect semantic boundaries, then uses a parallel greedy clustering algorithm to produce semantically coherent superpoints 13x faster than prior CPU-based methods.

## Approach

The method has three stages:

### Stage 1: Point Embedding via Contrastive Learning
A lightweight sparse CNN (3 layers, width 32, ~58k-89k parameters depending on dataset) learns to embed each point into a low-dimensional space (M=32 dimensions). The embedding is trained with a contrastive loss: adjacent points from the same semantic class (intra-edges) should have similar embeddings, while adjacent points from different classes (inter-edges) should have dissimilar embeddings. This is formulated as binary edge classification using pairwise affinity with a temperature parameter.

### Stage 2: GPU-Accelerated Superpoint Partitioning
A parallel greedy bottom-up merging algorithm clusters neighboring points with similar embeddings. Starting from each point as its own superpoint, it iteratively:
1. Computes merge gain for each adjacent superpoint pair based on embedding similarity and contour regularization
2. Removes conflicting merges (each node kept at most once as source)
3. Merges along weakly connected components
4. Recalibrates embeddings and repeats

This approximates minimizing a contour-regularized energy without requiring fixed cluster counts. The algorithm runs entirely on GPU using scatter operations.

### Stage 3: Superpoint-Based Semantic Segmentation
The learned superpoints are processed by a lightweight Superpoint Transformer (SPT) model (~330k parameters) that classifies superpoints into semantic categories. The predicted label is broadcast back to constituent points for dense segmentation.

## Main Claims

- **13x faster partitioning** than Parallel Cut Pursuit (CPU-based)
- **72x faster end-to-end inference** than PointTransformer-v3
- **~76 mIoU on S3DIS** matching point-based SOTA while using 120x fewer parameters
- **< 2MB VRAM** and real-time inference (>1.3M pts/s)
- **Generalizes** across indoor (S3DIS), mobile (KITTI-360), and aerial (DALES) domains with the same configuration

## What this gym reproduces (`method/ezsp/`)

Stages 1 and 2 on S3DIS, at the paper's settings: 3 cm voxel grid, 3-layer
submanifold sparse CNN of width 32 on colour (58,112 parameters, the paper's
58k), embedding M = 32, 8-NN graph, tau = 1, rho_intra = 0.1, binary focal
loss (gamma = 1), Adam lr 1e-4 / weight decay 1e-4 for 4500 steps of four
7 m crops, lambda = 0.02, w = 1, level-1 minimum size 5. The merge is a
pure-PyTorch port of the official `torch_graph_components` algorithm. Three
nested levels (fine, mid, coarse) are built hierarchically; each level's
minimum superpoint size (the paper's coarseness knob) is the smallest that
fits the gym's budget. Stage 3 (the SPT classifier) is not reproduced.
Reference result on Area 5 (seed 0): oracle mIoU 80.14 / 90.00 / 94.25 at
the coarse / mid / fine budgets (voxelization baseline 49.47 / 63.79 / 78.46).
