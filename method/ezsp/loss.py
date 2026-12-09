"""Semantic-transition loss (paper Eq. 1-2, official PartitionCriterion).

Edges of the k-NN graph are intra-edges (same label) or inter-edges. The
affinity a = exp(-||X_p - X_q|| / tau) should be 1 on intra-edges and 0 on
inter-edges. Adaptive sampling keeps every inter-edge and randomly drops
intra-edges until they are at most rho_intra of the sampled edges
(rho_intra = 0.1 on S3DIS). The official code uses a binary focal loss with
gamma = 1 and balanced class weight 0.5.
"""

from __future__ import annotations

import torch


def transition_loss(emb: torch.Tensor, labels: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
                    rho_intra: float = 0.1, tau: float = 1.0, gamma: float = 1.0,
                    eps: float = 1e-6, generator: torch.Generator | None = None):
    intra = labels[u] == labels[v]
    inter_idx = torch.nonzero(~intra).squeeze(1)
    if inter_idx.numel() == 0:
        return None
    intra_idx = torch.nonzero(intra).squeeze(1)
    n_intra = min(intra_idx.numel(), int(rho_intra / (1.0 - rho_intra) * inter_idx.numel()))
    perm = torch.randperm(intra_idx.numel(), device=emb.device, generator=generator)[:n_intra]
    keep = torch.cat([inter_idx, intra_idx[perm]])
    diff = emb[u[keep]] - emb[v[keep]]
    dist = torch.sqrt((diff * diff).sum(dim=1) + 1e-12)
    affinity = torch.exp(-dist / tau)
    target = intra[keep]
    p = torch.where(target, affinity, 1.0 - affinity)
    p = eps + (1.0 - 2.0 * eps) * p
    loss = 0.5 * (1.0 - p) ** gamma * -torch.log(p)
    return loss.mean()
