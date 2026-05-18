# Problem Definition

## Task

Assign a semantic class label to every point in a large 3D point cloud. Inputs
are point coordinates plus available per-point attributes such as color or
intensity. Outputs are dense per-point class predictions using the benchmark's
label set.

## Motivation

Large indoor, outdoor mobile-mapping, and aerial point clouds can contain
millions of points. Practical segmentation systems need strong semantic quality
while remaining small enough to run on limited hardware and scalable enough for
large scenes.

## Required Properties

A valid solution should:

- use only the official training data for the benchmark split being reported;
- predict labels for all evaluated points, not only a subsample;
- keep model capacity within the lightweight regime measured by
  `param_count_M`;
- preserve the official train/test split and class definitions for each
  dataset.

## Success Criteria

Success is measured primarily by semantic segmentation quality, especially
mean Intersection over Union (`mIoU`). Because the benchmark targets efficient
3D segmentation, model size is also a scored constraint: improving accuracy by
using a substantially larger model is not a valid improvement for this gym.
