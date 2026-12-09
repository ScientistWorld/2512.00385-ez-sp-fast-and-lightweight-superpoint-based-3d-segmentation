"""EZ-SP point-embedding backbone: a 3-layer submanifold sparse CNN.

Paper (Sec. IV-A): sparse CNN with three layers of width [32, 32, 32],
3x3x3 kernels, embedding dimension M = 32, ~58k parameters on S3DIS, input
colour only (official config `partition_hf: [rgb]`). The official blocks
are Conv -> GroupNorm -> LeakyReLU; the last layer outputs the embedding.

The submanifold convolution is written in plain PyTorch: outputs exist only
at occupied voxels, and each of the 27 kernel offsets has its own weight
matrix applied to the neighbour found at that offset (zero if empty).
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class SubmanifoldConv3d(nn.Module):
    def __init__(self, cin: int, cout: int, kernel_volume: int = 27):
        super().__init__()
        self.cin, self.cout, self.kv = cin, cout, kernel_volume
        self.weight = nn.Parameter(torch.empty(kernel_volume * cin, cout))
        self.bias = nn.Parameter(torch.zeros(cout))
        bound = 1.0 / math.sqrt(kernel_volume * cin)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
        # nbr: (N, 27) neighbour indices, -1 where the voxel is empty
        valid = (nbr >= 0).unsqueeze(-1).to(x.dtype)
        gathered = x[nbr.clamp(min=0)] * valid          # (N, 27, cin)
        return gathered.reshape(x.shape[0], -1) @ self.weight + self.bias


class TransitionCNN(nn.Module):
    def __init__(self, in_dim: int = 3, width: int = 32, out_dim: int = 32,
                 depth: int = 3, groups: int = 4):
        super().__init__()
        dims = [in_dim] + [width] * (depth - 1) + [out_dim]
        self.convs = nn.ModuleList(SubmanifoldConv3d(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.norms = nn.ModuleList(nn.GroupNorm(groups, d) for d in dims[1:-1])

    def forward(self, feats: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
        x = feats
        for i, conv in enumerate(self.convs):
            x = conv(x, nbr)
            if i < len(self.norms):
                # GroupNorm statistics over all voxels of the cloud
                x = self.norms[i](x.t().unsqueeze(0)).squeeze(0).t()
                x = F.leaky_relu(x)
        return x


def parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
