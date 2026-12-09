#!/usr/bin/env python3
"""Quick numerical checks of the hand-written pieces of the EZ-SP backbone.

1. The gather-only backward of the submanifold convolution equals autograd's
   scatter-add backward (float64, random sparse cloud).
2. The (N, C) GroupNorm equals nn.GroupNorm on (1, C, N).
3. Timing of one training-sized forward/backward pass.

Usage: python3 -m method.ezsp.selftest
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from method.ezsp.graph import OFFSETS_3x3x3, neighbor_table  # noqa: E402
from method.ezsp.model import TransitionCNN, _group_norm, neighbour_gather  # noqa: E402


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(0)
    grid = torch.stack(torch.meshgrid(*[torch.arange(24)] * 3, indexing="ij"), -1).reshape(-1, 3)
    coords = grid[torch.rand(grid.shape[0], generator=g) < 0.3].to(dev)
    nbr = neighbor_table(coords, OFFSETS_3x3x3)
    x = torch.randn(coords.shape[0], 5, dtype=torch.float64, generator=g).to(dev)
    gout = torch.randn(coords.shape[0], 27, 5, dtype=torch.float64, generator=g).to(dev)

    x1 = x.clone().requires_grad_(True)
    (neighbour_gather(x1, nbr) * gout).sum().backward()
    x2 = x.clone().requires_grad_(True)
    valid = (nbr >= 0).unsqueeze(-1).to(x2.dtype)
    ((x2[nbr.clamp(min=0)] * valid) * gout).sum().backward()
    err = (x1.grad - x2.grad).abs().max().item()
    print(f"[selftest] gather backward max |diff| = {err:.3e} on {coords.shape[0]} voxels", flush=True)
    assert err < 1e-10, err

    gn = torch.nn.GroupNorm(4, 32).to(dev).double()
    with torch.no_grad():
        gn.weight.normal_(); gn.bias.normal_()
    y = torch.randn(coords.shape[0], 32, dtype=torch.float64, generator=g).to(dev)
    ref = gn(y.t().unsqueeze(0)).squeeze(0).t()
    err = (ref - _group_norm(y, gn)).abs().max().item()
    print(f"[selftest] group norm max |diff| = {err:.3e}", flush=True)
    assert err < 1e-8, err

    # timing on a dense-ish slab of ~150k voxels
    big = torch.stack(torch.meshgrid(torch.arange(400), torch.arange(400), torch.arange(3),
                                     indexing="ij"), -1).reshape(-1, 3)
    big = big[torch.rand(big.shape[0], generator=g) < 0.3].to(dev)
    model = TransitionCNN().to(dev)
    feats = torch.rand(big.shape[0], 3, device=dev)
    for i in range(4):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        nb = neighbor_table(big, OFFSETS_3x3x3)
        model(feats, nb).pow(2).mean().backward()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        print(f"[selftest] fwd+bwd on {big.shape[0]} voxels: {time.time() - t:.3f}s", flush=True)
    print("[selftest] OK", flush=True)


if __name__ == "__main__":
    main()
