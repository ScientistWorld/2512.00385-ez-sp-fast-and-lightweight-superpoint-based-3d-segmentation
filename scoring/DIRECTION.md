# Research Direction

## Research Problem
The benchmark studies efficient semantic segmentation for large 3D point
clouds. The central question is how to obtain competitive segmentation quality
while keeping the model small enough for lightweight superpoint-based
processing.

## Core Contribution
Future work should improve the quality and efficiency of superpoint-based 3D
segmentation under a strict model-size budget. Improvements should target how
point clouds are partitioned into useful regions and how those regions are used
for semantic prediction, not simply scale up the recognizer.

## Approach Scope
In-scope work may redesign the superpoint construction, multi-scale region
structure, graph features, lightweight region classifier, training losses,
sampling strategy, or optimization schedule. The resulting system must still be
a lightweight superpoint-based 3D segmentation method evaluated on the same
datasets and splits.

## Out of Bounds
Replacing the benchmark with a large dense point transformer, voxel network, or
ensemble sidesteps the paper's lightweight superpoint-segmentation question.
Using external labeled point-cloud corpora, changing the held-out splits, or
reporting unscored qualitative outputs is also out of scope.
