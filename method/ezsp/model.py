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

from method.ezsp.graph import OFFSETS_3x3x3


def _opposite(offs: torch.Tensor) -> torch.Tensor:
    """opp[k] = index of the offset -offs[k] in the same offset table."""
    lut = {tuple(o): i for i, o in enumerate(offs.tolist())}
    return torch.tensor([lut[tuple(-x for x in o)] for o in offs.tolist()], dtype=torch.long)


OPP_3x3x3 = _opposite(OFFSETS_3x3x3)


class _NeighbourGather(torch.autograd.Function):
    """out[q, k] = x[nbr[q, k]] (zero where nbr = -1).

    The neighbour relation is symmetric: nbr[q, k] = p  <=>  nbr[p, opp(k)] = q.
    The gradient is therefore itself a gather,
        dx[p] = sum_k dout[nbr[p, opp(k)], k],
    which is exact, deterministic and avoids the scatter-add that autograd
    would otherwise emit (all missing neighbours would pile onto one row)."""

    @staticmethod
    def forward(ctx, x, nbr, opp):
        valid = (nbr >= 0).unsqueeze(-1).to(x.dtype)
        ctx.save_for_backward(nbr, opp)
        return x[nbr.clamp(min=0)] * valid

    @staticmethod
    def backward(ctx, g):
        nbr, opp = ctx.saved_tensors
        src = nbr[:, opp]                                   # (N, K)
        valid = (src >= 0).unsqueeze(-1).to(g.dtype)
        k = torch.arange(src.shape[1], device=src.device)
        gx = (g[src.clamp(min=0), k[None, :]] * valid).sum(1)
        return gx, None, None


def neighbour_gather(x: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
    if not (torch.is_grad_enabled() and x.requires_grad):
        valid = (nbr >= 0).unsqueeze(-1).to(x.dtype)
        return x[nbr.clamp(min=0)] * valid
    assert nbr.shape[1] == OPP_3x3x3.numel(), "nbr must follow OFFSETS_3x3x3"
    return _NeighbourGather.apply(x, nbr, OPP_3x3x3.to(nbr.device))


class SubmanifoldConv3d(nn.Module):
    def __init__(self, cin: int, cout: int, kernel_volume: int = 27):
        super().__init__()
        self.cin, self.cout, self.kv = cin, cout, kernel_volume
        self.weight = nn.Parameter(torch.empty(kernel_volume * cin, cout))
        self.bias = nn.Parameter(torch.zeros(cout))
        bound = 1.0 / math.sqrt(kernel_volume * cin)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
        # nbr: (N, 27) neighbour indices in OFFSETS_3x3x3 order, -1 where empty
        gathered = neighbour_gather(x, nbr)             # (N, 27, cin)
        return gathered.reshape(x.shape[0], -1) @ self.weight + self.bias


def _group_norm(x: torch.Tensor, gn: nn.GroupNorm) -> torch.Tensor:
    """GroupNorm over all voxels of one cloud, x: (N, C). Same parameters and
    statistics as nn.GroupNorm on (1, C, N), without the transposes."""
    n, c = x.shape
    xg = x.view(n, gn.num_groups, c // gn.num_groups)
    mean = xg.mean(dim=(0, 2), keepdim=True)
    var = xg.var(dim=(0, 2), unbiased=False, keepdim=True)
    xg = (xg - mean) * torch.rsqrt(var + gn.eps)
    return xg.reshape(n, c) * gn.weight + gn.bias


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
                x = F.leaky_relu(_group_norm(x, self.norms[i]))
        return x


def parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
