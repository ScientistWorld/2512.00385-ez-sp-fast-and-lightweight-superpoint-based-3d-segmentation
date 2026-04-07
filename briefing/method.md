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
