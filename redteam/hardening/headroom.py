#!/usr/bin/env python3
"""Headroom check: a label-aware partition inside the same budgets.

Uses the hidden-test ground truth (so it is an upper-bound reference, not a
method): start from the 26-connected pieces of constant ground-truth label,
then repeatedly merge every piece smaller than a threshold s into the
adjacent piece it shares the most voxel faces with (only small pieces
initiate merges, so two large pieces are never fused), raising s
geometrically until the count fits each level's budget. Every superpoint is
connected by construction; the only impurity comes from the small fragments
that were absorbed. The partition is written as a normal submission
(`label_oracle`) and scored by the unchanged hidden test.

Usage: python3 redteam/hardening/headroom.py --out <predictions root>
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("hidden_eval", ROOT / "eval" / "test" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def coalesce(a, b, w, n):
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key, inv = np.unique(lo * n + hi, return_inverse=True)
    return key // n, key % n, np.bincount(inv, weights=w).astype(np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ts = ev.TestSet(ev.ASSETS)
    n = ts.n_total
    src = np.concatenate([s.astype(np.int64) + ts.bounds[i] for i, (s, _) in enumerate(ts.pairs)])
    dst = np.concatenate([d.astype(np.int64) + ts.bounds[i] for i, (_, d) in enumerate(ts.pairs)])
    lab = ts.labels
    same = lab[src] == lab[dst]
    g = coo_matrix((np.ones(int(same.sum()), np.int8), (src[same], dst[same])), shape=(n, n))
    k, assign = connected_components(g, directed=False)
    print(f"[headroom] {k} constant-label pieces over {n} voxels", flush=True)
    S = np.bincount(assign, minlength=k).astype(np.int64)
    eu, evv, ew = coalesce(assign[src[~same]], assign[dst[~same]], np.ones(int((~same).sum())), k)
    del src, dst, same, g

    levels = sorted(ts.budgets, key=lambda l: -ts.budgets[l])  # fine -> coarse
    out = {}
    s = 2
    while levels:
        while True:  # merge rounds at threshold s
            k = S.shape[0]
            a = np.concatenate([eu, evv]); b = np.concatenate([evv, eu]); w = np.concatenate([ew, ew])
            sm = S[a] < s
            a, b, w = a[sm], b[sm], w[sm]
            if a.size == 0:
                break
            order = np.lexsort((b, -S[b], -w, a))
            a, b = a[order], b[order]
            first = np.r_[True, a[1:] != a[:-1]]
            mg = coo_matrix((np.ones(int(first.sum()), np.int8), (a[first], b[first])), shape=(k, k))
            k2, step = connected_components(mg, directed=False)
            if k2 == k:
                break
            assign = step[assign]
            S = np.bincount(step, weights=S, minlength=k2).astype(np.int64)
            uu, vv = step[eu], step[evv]
            keep = uu != vv
            eu, evv, ew = coalesce(uu[keep], vv[keep], ew[keep], k2)
        while levels and S.shape[0] <= ts.budgets[levels[0]]:
            out[levels[0]] = assign.astype(np.int32).copy()
            print(f"[headroom] {levels[0]}: {S.shape[0]} pieces at min size {s} "
                  f"(budget {ts.budgets[levels[0]]})", flush=True)
            levels.pop(0)
        s = max(s + 1, int(np.ceil(s * 1.1)))
        if s > 10**8:
            raise RuntimeError("could not reach the budgets")
    d = Path(args.out) / "label_oracle" / "test"
    d.mkdir(parents=True, exist_ok=True)
    for lvl, ids in out.items():
        np.save(d / f"{lvl}.npy", ids)
    print(f"[headroom] wrote {d}", flush=True)


if __name__ == "__main__":
    main()
