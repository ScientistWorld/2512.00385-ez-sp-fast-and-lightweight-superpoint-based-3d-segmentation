"""Voxel-grid neighbourhoods on the GPU (pure PyTorch).

Voxels carry non-negative integer grid coordinates. Neighbours are found by
hashing coordinates to int64 keys, sorting once and binary-searching every
offset (no CUDA extension needed).
"""

from __future__ import annotations

import itertools

import torch

_SHIFT = 21  # 21 bits per axis after the +2 margin


def _keys(c: torch.Tensor) -> torch.Tensor:
    c = c.long() + 2
    return (c[:, 0] << (2 * _SHIFT)) | (c[:, 1] << _SHIFT) | c[:, 2]


def offsets(radius: int, include_center: bool = True) -> torch.Tensor:
    """All integer offsets in [-r, r]^3, ordered by (squared norm, lexicographic)."""
    offs = [o for o in itertools.product(range(-radius, radius + 1), repeat=3)
            if include_center or o != (0, 0, 0)]
    offs.sort(key=lambda o: (o[0] ** 2 + o[1] ** 2 + o[2] ** 2, o))
    return torch.tensor(offs, dtype=torch.long)


OFFSETS_3x3x3 = offsets(1)                       # 27, centre first
OFFSETS_26 = offsets(1, include_center=False)    # 26, nearest first


def neighbor_table(coords: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """(N, K) index of the voxel at coords + offs[k], or -1 if empty."""
    coords = coords.long()
    key = _keys(coords)
    order = torch.argsort(key)
    skey = key[order]
    offs = offs.to(coords.device)
    q = _keys((coords[:, None, :] + offs[None, :, :]).reshape(-1, 3))
    pos = torch.searchsorted(skey, q).clamp_(max=skey.numel() - 1)
    hit = skey[pos] == q
    idx = torch.where(hit, order[pos], torch.full_like(pos, -1))
    return idx.view(coords.shape[0], offs.shape[0])


def knn_edges(coords: torch.Tensor, k: int = 8, nbr26: torch.Tensor | None = None):
    """Undirected k-nearest-neighbour graph (k=8 as in the paper), searched in
    the 26-neighbourhood of each voxel with a fixed tie-break order.
    Returns (u, v) with u < v, each undirected edge once."""
    if nbr26 is None:
        nbr26 = neighbor_table(coords, OFFSETS_26)
    exists = nbr26 >= 0
    rank = torch.cumsum(exists.long(), dim=1)
    keep = exists & (rank <= k)
    n = coords.shape[0]
    src = torch.arange(n, device=coords.device)[:, None].expand_as(nbr26)[keep]
    dst = nbr26[keep]
    a = torch.minimum(src, dst)
    b = torch.maximum(src, dst)
    key = torch.unique(a * n + b)
    return key // n, key % n
