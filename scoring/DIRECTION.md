# Research Direction

## Research Problem
Superpoint-based 3D segmentation is only as good as its partition: a
superpoint that straddles two objects caps the accuracy of every downstream
classifier. The question is how to partition raw colored point clouds into
superpoints that are as semantically pure as possible for a given number of
superpoints, with a small model that needs no handcrafted features.

## What counts as progress
Higher oracle mIoU at the same superpoint budgets on held-out S3DIS Area 5,
at all three budgets, with a lightweight partition model (<= 100k
parameters). Better boundary-sensitive embeddings, better training losses or
sampling, better graph construction, better merging or allocation of the
superpoint budget across regions and rooms are all in scope.

## Out of Bounds
Using Area 5 labels in any way, external labelled data, large backbones or
ensembles, and non-contiguous "superpoints" (they are split into pieces and
counted against the budget anyway).
