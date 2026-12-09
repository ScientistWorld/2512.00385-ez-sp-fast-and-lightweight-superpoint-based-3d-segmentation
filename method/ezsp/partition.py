"""Parallel greedy contour-prior partition (paper Sec. III-B, Alg. 2).

Pure-PyTorch port of the official `merge_components_by_contour_prior`
(torch_graph_components). Energy (Eq. 3):
    Omega(Y) = sum_p ||X_p - Y_p||^2 + lambda * sum_(p,q) w_pq [Y_p != Y_q]
Merging adjacent components P, Q changes the energy by (Prop. 1)
    dH(P, Q) = |P||Q| / (|P|+|Q|) * ||X_P - X_Q||^2 - lambda * w_PQ
(the negative of the paper's merge gain). Each iteration:
  1. candidate merges: every component's best neighbour (lowest dH);
  2. keep it if the component is smaller than min_size or dH <= 0
     (each component is the source of at most one merge);
  3. merge the weakly connected components of the merge graph;
  4. recompute component means, sizes and the summed edge weights; repeat.
The merge graph is a forest plus mutual pairs (ties broken by edge index), so
its weakly connected components are found by pointer jumping.

Hierarchy (Sec. III-B): a level partitions the components of the level
below with the same algorithm. Coarseness is controlled by the minimum
superpoint size (Sec. III-C); `fit_budget` picks, for a whole split at once,
the smallest min_size whose superpoint count fits a given budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Graph:
    X: torch.Tensor  # (n, d) float64 component mean embeddings
    S: torch.Tensor  # (n,) float64 component sizes (voxels)
    u: torch.Tensor  # (m,) edge endpoints, u < v, each edge once
    v: torch.Tensor
    w: torch.Tensor  # (m,) float64 summed edge weights

    @property
    def n(self) -> int:
        return int(self.X.shape[0])


def coalesce(u, v, w, n):
    a = torch.minimum(u, v)
    b = torch.maximum(u, v)
    key, inv = torch.unique(a * n + b, return_inverse=True)
    w2 = torch.zeros(key.numel(), dtype=w.dtype, device=w.device).index_add_(0, inv, w)
    return key // n, key % n, w2


def _merge_step(g: Graph, reg: float, min_size: float):
    n, m = g.n, g.u.numel()
    if m == 0:
        return None
    diff = g.X[g.u] - g.X[g.v]
    dH = g.S[g.u] * g.S[g.v] / (g.S[g.u] + g.S[g.v]) * (diff * diff).sum(1) - reg * g.w
    src = torch.cat([g.u, g.v])
    dst = torch.cat([g.v, g.u])
    dHH = torch.cat([dH, dH])
    eid = torch.arange(m, device=dH.device).repeat(2)
    best = torch.full((n,), float("inf"), dtype=dH.dtype, device=dH.device)
    best = best.scatter_reduce(0, src, dHH, reduce="amin", include_self=True)
    cand = dHH == best[src]
    beid = torch.full((n,), m, dtype=torch.long, device=dH.device)
    beid = beid.scatter_reduce(0, src[cand], eid[cand], reduce="amin", include_self=True)
    has = beid < m
    nodes = torch.nonzero(has).squeeze(1)
    e = beid[nodes]
    tgt = torch.where(g.u[e] == nodes, g.v[e], g.u[e])
    ok = (g.S[nodes] < min_size) | (best[nodes] <= 0)
    nodes, tgt = nodes[ok], tgt[ok]
    if nodes.numel() == 0:
        return None
    idx = torch.arange(n, device=dH.device)
    parent = idx.clone()
    parent[nodes] = tgt
    # mutual best pairs i <-> j: the smaller index becomes the root
    mutual = (parent[parent] == idx) & (parent != idx) & (idx < parent)
    parent[mutual] = idx[mutual]
    while True:
        nxt = parent[parent]
        if torch.equal(nxt, parent):
            break
        parent = nxt
    _, assign = torch.unique(parent, return_inverse=True)
    return assign


def _contract(g: Graph, assign: torch.Tensor) -> Graph:
    k = int(assign.max()) + 1
    S = torch.zeros(k, dtype=g.S.dtype, device=g.S.device).index_add_(0, assign, g.S)
    X = torch.zeros((k, g.X.shape[1]), dtype=g.X.dtype, device=g.X.device)
    X = X.index_add_(0, assign, g.X * g.S[:, None]) / S[:, None]
    uu, vv = assign[g.u], assign[g.v]
    keep = uu != vv
    u, v, w = coalesce(uu[keep], vv[keep], g.w[keep], k)
    return Graph(X, S, u, v, w)


def merge(g: Graph, reg: float, min_size: float, max_iterations: int = -1):
    """Greedy merging until no valid merge remains. Returns (assignment of the
    input nodes to output components, contracted graph)."""
    assign = torch.arange(g.n, device=g.X.device)
    it = 0
    while max_iterations <= 0 or it < max_iterations:
        step = _merge_step(g, reg, min_size)
        if step is None:
            break
        k = int(step.max()) + 1
        if k == g.n:
            break
        g = _contract(g, step)
        assign = step[assign]
        it += 1
    return assign, g


def voxel_graph(emb: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> Graph:
    X = emb.double()
    S = torch.ones(X.shape[0], dtype=torch.float64, device=X.device)
    w = torch.ones(u.numel(), dtype=torch.float64, device=X.device)
    return Graph(X, S, u, v, w)


def concat_graphs(graphs: list[Graph]) -> tuple[Graph, list[int]]:
    offs, X, S, U, V, W = [], [], [], [], [], []
    o = 0
    for g in graphs:
        offs.append(o)
        X.append(g.X); S.append(g.S); U.append(g.u + o); V.append(g.v + o); W.append(g.w)
        o += g.n
    return Graph(torch.cat(X), torch.cat(S), torch.cat(U), torch.cat(V), torch.cat(W)), offs


def fit_budget(g: Graph, budget: int, reg: float, max_min_size: int = 1 << 24):
    """Smallest min_size such that merging g yields at most `budget`
    components. Rooms in g are disconnected, so the whole split is merged in
    one call and the budget is shared across rooms (the partition adapts to
    each room's complexity)."""
    if g.n <= budget:
        return torch.arange(g.n, device=g.X.device), g, {"min_size": None, "count": g.n}
    lo, hi = 1, 2
    a_hi, g_hi = merge(g, reg, hi)
    while g_hi.n > budget and hi < max_min_size:
        lo, hi = hi, hi * 2
        a_hi, g_hi = merge(g, reg, hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        a_mid, g_mid = merge(g, reg, mid)
        if g_mid.n <= budget:
            hi, a_hi, g_hi = mid, a_mid, g_mid
        else:
            lo = mid
    return a_hi, g_hi, {"min_size": hi, "count": g_hi.n}
