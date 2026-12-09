"""Handcrafted point features (the paper's ablation A) and CNN inputs.

Ablation A replaces the learned CNN embedding by handcrafted geometric
features (Demantke et al.): local-covariance linearity, planarity,
scattering and verticality, here computed over each voxel's 5x5x5
neighbourhood, concatenated with colour. Zero trainable parameters.
"""

from __future__ import annotations

import torch

from method.ezsp.graph import neighbor_table, offsets

VOXEL = 0.03


def handcrafted_features(coords: torch.Tensor, rgb: torch.Tensor, radius: int = 2) -> torch.Tensor:
    nbr = neighbor_table(coords, offsets(radius))
    valid = (nbr >= 0).double()
    pos = coords.double() * VOXEL
    q = pos[nbr.clamp(min=0)]                                  # (N, K, 3)
    cnt = valid.sum(1).clamp(min=1.0)
    mean = (q * valid[..., None]).sum(1) / cnt[:, None]
    d = (q - mean[:, None, :]) * valid[..., None]
    cov = d.transpose(1, 2) @ d / cnt[:, None, None]
    evals, evecs = torch.linalg.eigh(cov)                      # ascending
    evals = evals.clamp(min=0.0)
    l3, l2, l1 = evals[:, 0], evals[:, 1], evals[:, 2] + 1e-12
    linearity = (l1 - l2) / l1
    planarity = (l2 - l3) / l1
    scattering = l3 / l1
    verticality = evecs[:, 2, 0].abs()                          # |n_z| of the surface normal
    geo = torch.stack([linearity, planarity, scattering, verticality], dim=1)
    geo = torch.where((cnt >= 4)[:, None], geo, torch.zeros_like(geo))
    return torch.cat([rgb.double(), geo], dim=1).float()


IN_DIMS = {"rgb": 3, "rgb_geo": 7}


def cnn_input(coords: torch.Tensor, rgb: torch.Tensor, kind: str = "rgb") -> torch.Tensor:
    """Per-voxel CNN input. "rgb" (paper): colour in [0, 1]. "rgb_geo"
    (variant): colour + the four local geometric descriptors above."""
    if kind == "rgb":
        return rgb
    if kind == "rgb_geo":
        return handcrafted_features(coords, rgb)
    raise ValueError(kind)
