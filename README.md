# EZ-SP: Fast and Lightweight Superpoint-Based 3D Segmentation

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2512.00385"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2512.00385-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2512.00385](https://arxiv.org/abs/2512.00385) |
|:---|:---|
| **Domain** | 3D Computer Vision / Point Cloud Semantic Segmentation |
| **TL;DR** | A learnable GPU-based superpoint partitioning algorithm that enables fast, lightweight 3D semantic segmentation of large-scale point clouds, matching SOTA accuracy with 120x fewer parameters and 72x faster inference than prior methods. |

## Summary

EZ-SP addresses the computational bottleneck in superpoint-based 3D semantic segmentation by replacing slow CPU-bound partitioning with a fast, learnable GPU algorithm. The method trains a compact (<60k parameters) sparse CNN to detect semantic boundaries using contrastive learning on point embeddings, then uses a parallel greedy clustering algorithm to produce coherent superpoints 13x faster than prior methods. Combined with a lightweight superpoint classifier (~330k params), the full pipeline achieves competitive accuracy on indoor, outdoor, and aerial benchmarks while fitting in under 2MB of VRAM and running at real-time speeds.

## The paper's method

EZ-SP replaces the CPU-bound, handcrafted superpoint partitioning step used in prior superpoint-based 3D segmentation methods (like Superpoint Transformer) with a learnable, fully GPU-accelerated partitioning algorithm. The method trains a lightweight (<60k parameters) sparse CNN to learn point embeddings that detect semantic boundaries, then uses a parallel greedy clustering algorithm to produce semantically coherent superpoints 13x faster than prior CPU-based methods.

## Key results of the paper

- **S3DIS 6-Fold mIoU: 76.1** with only 392k total parameters (vs. 46.2M params for PointTransformer-v3 at 77.7)
- **S3DIS Area 5 mIoU: 69.6** matching SPT (68.9) with faster partitioning
- **13x faster partitioning** than Parallel Cut Pursuit, **72x faster end-to-end inference** than PointTransformer-v3
- **KITTI-360 Val mIoU: 62.0**, **DALES test mIoU: 79.4** — strong generalization across domains
- Real-time throughput: **>1.3M points/s** matching automotive LiDAR acquisition rate

## Run it

```bash
pip install sciworld
sw research 2512.00385 --mode innovate --agent claude-code
sw evaluate 2512.00385
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

