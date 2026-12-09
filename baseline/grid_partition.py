#!/usr/bin/env python3
"""Voxelization baseline (paper Sec. IV-B): a regular grid partition.

No learning and no labels. For each budget level, one global cell size (in
3 cm voxels) is chosen by bisection so that the number of superpoints -
26-connected pieces of the grid cells - over the whole split fits the
budget. The pieces are written as the superpoint ids.

Usage: python3 baseline/grid_partition.py [--method grid_partition]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.s3dis_tools.benchmark import (  # noqa: E402
    LEVELS, budget, load_room, neighbor_pairs, split_rooms, write_prediction,
)


def grid_pieces(coords_list, pairs_list, cell: float):
    out, count = [], 0
    for coords, (s, d) in zip(coords_list, pairs_list):
        c = np.floor(coords / cell).astype(np.int64)
        key = (c[:, 0] << 40) | (c[:, 1] << 20) | c[:, 2]
        _, cid = np.unique(key, return_inverse=True)
        same = cid[s] == cid[d]
        n = coords.shape[0]
        g = coo_matrix((np.ones(int(same.sum()), dtype=np.int8), (s[same], d[same])), shape=(n, n))
        k, comp = connected_components(g, directed=False)
        out.append(comp.astype(np.int64))
        count += int(k)
    return count, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="grid_partition")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--iterations", type=int, default=22)
    ap.add_argument("--pred-root", default=str(ROOT / "predictions"))
    args = ap.parse_args()
    for split in args.splits:
        coords_list = [load_room(n)["coords"] for n in split_rooms(split)]
        pairs_list = [neighbor_pairs(c) for c in coords_list]
        stats = {}
        for level in LEVELS:
            b = budget(split, level)
            lo, hi = 0.0, np.log(4096.0)   # log cell size, in voxels
            best = grid_pieces(coords_list, pairs_list, 4096.0)
            best_cell = 4096.0
            for _ in range(args.iterations):
                mid = 0.5 * (lo + hi)
                cnt, pieces = grid_pieces(coords_list, pairs_list, float(np.exp(mid)))
                if cnt <= b:
                    hi, best, best_cell = mid, (cnt, pieces), float(np.exp(mid))
                else:
                    lo = mid
            cnt, pieces = best
            write_prediction(args.method, split, level, np.concatenate(pieces), root=args.pred_root)
            stats[level] = {"budget": b, "count": cnt, "cell_voxels": best_cell}
            print(f"[grid] {split} {level}: cell {best_cell * 3:.1f} cm, {cnt} superpoints (budget {b})",
                  flush=True)
        out = Path(args.pred_root) / args.method / f"stats_{split}.json"
        out.write_text(json.dumps({"method": args.method, "parameters": 0, **stats}, indent=1))


if __name__ == "__main__":
    main()
