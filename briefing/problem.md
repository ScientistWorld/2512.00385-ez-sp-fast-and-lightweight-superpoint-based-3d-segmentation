# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

3D semantic segmentation of large-scale point clouds — assigning semantic labels (e.g., "chair", "floor", "wall") to every point in a 3D scan. Point clouds from LiDAR and depth sensors can contain millions of points and must be processed under strict latency constraints. State-of-the-art 3D segmentation models are often too large (tens of millions of parameters), too slow (cannot process real-time streams), or require too much memory to run on single consumer GPUs.

## Why It Matters

Accurate 3D semantic segmentation is critical for robotic perception (autonomous driving, navigation, mapping), AR/VR, and large-scale smart city applications. Real-world point clouds often contain millions of points — for instance, automotive LiDAR acquires ~1.3M points per second. Methods must process these at acquisition speed without expensive hardware.

## Success Criteria

A successful solution should:
- Achieve competitive semantic segmentation accuracy (mIoU) on benchmark 3D point cloud datasets
- Process large point clouds efficiently on single consumer-grade GPUs
- Have a small model footprint (fewer parameters, lower VRAM usage)
- Support real-time inference on streaming data
- Generalize across diverse sensing modalities (indoor scans, mobile LiDAR, aerial LiDAR)
