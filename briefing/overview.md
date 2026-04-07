# Overview

- **Paper ID:** 2512.00385
- **Title:** EZ-SP: Fast and Lightweight Superpoint-Based 3D Segmentation
- **Domain:** 3D Computer Vision / Point Cloud Semantic Segmentation
- **TL;DR:** A learnable GPU-based superpoint partitioning algorithm that enables fast, lightweight 3D semantic segmentation of large-scale point clouds, matching SOTA accuracy with 120x fewer parameters and 72x faster inference than prior methods.

## Short Summary

EZ-SP addresses the computational bottleneck in superpoint-based 3D semantic segmentation by replacing slow CPU-bound partitioning with a fast, learnable GPU algorithm. The method trains a compact (<60k parameters) sparse CNN to detect semantic boundaries using contrastive learning on point embeddings, then uses a parallel greedy clustering algorithm to produce coherent superpoints 13x faster than prior methods. Combined with a lightweight superpoint classifier (~330k params), the full pipeline achieves competitive accuracy on indoor, outdoor, and aerial benchmarks while fitting in under 2MB of VRAM and running at real-time speeds.

## Key Results

- **S3DIS 6-Fold mIoU: 76.1** with only 392k total parameters (vs. 46.2M params for PointTransformer-v3 at 77.7)
- **S3DIS Area 5 mIoU: 69.6** matching SPT (68.9) with faster partitioning
- **13x faster partitioning** than Parallel Cut Pursuit, **72x faster end-to-end inference** than PointTransformer-v3
- **KITTI-360 Val mIoU: 62.0**, **DALES test mIoU: 79.4** — strong generalization across domains
- Real-time throughput: **>1.3M points/s** matching automotive LiDAR acquisition rate
