#!/usr/bin/env python3
"""Visible evaluation: superpoint-partition purity on the validation rooms.

Validation rooms (data/splits.json "val") are 41 labelled rooms of S3DIS
Areas 1-4 and 6, voxelized at 3 cm by data/s3dis_tools/prepare.py. A method
writes predictions/<method>/val/<level>.npy (one integer superpoint id per
voxel, rooms concatenated in split order). For each budget level this script
splits every submitted superpoint into its 26-connected pieces, checks the
piece count against the level's budget, labels each piece with its majority
class and reports the oracle mIoU. Over budget, missing or malformed output
scores 0 on every metric.

Usage: python3 eval/train/evaluate.py [--predictions-root DIR] [--output FILE]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "s3dis_partition_area5"
RATIOS = {"coarse": 1080, "mid": 360, "fine": 120}
N_CLASSES = 13
SLOT = "ezsp"


def _room_graph(coords: np.ndarray):
    """Unordered 26-neighbour voxel pairs of one room."""
    c = coords.astype(np.int64) + 1
    code = c[:, 0] * (1 << 26) + c[:, 1] * (1 << 13) + c[:, 2]
    srt = np.argsort(code, kind="stable")
    code_sorted = code[srt]
    a_parts, b_parts = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                q = code + dx * (1 << 26) + dy * (1 << 13) + dz
                j = np.searchsorted(code_sorted, q).clip(max=len(code_sorted) - 1)
                ok = code_sorted[j] == q
                a_parts.append(np.nonzero(ok)[0])
                b_parts.append(srt[j[ok]])
    return np.concatenate(a_parts), np.concatenate(b_parts)


def load_validation():
    rooms = json.loads((ROOT / "data" / "splits.json").read_text())["val"]
    vox = ROOT / "data" / "downloads" / "s3dis_vox"
    graphs, labels, sizes = [], [], []
    for r in rooms:
        d = np.load(vox / f"{r}.npz")
        graphs.append(_room_graph(d["coords"]))
        labels.append(d["labels"].astype(np.int64))
        sizes.append(d["coords"].shape[0])
    return rooms, graphs, labels, np.array(sizes, dtype=np.int64)


def oracle_miou(ids, graphs, labels, sizes):
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    pieces = 0
    for r, (a, b) in enumerate(graphs):
        s = ids[offsets[r]:offsets[r + 1]]
        lab = labels[r]
        keep = s[a] == s[b]
        n = sizes[r]
        adj = csr_matrix((np.ones(keep.sum(), dtype=np.float32), (a[keep], b[keep])), shape=(n, n))
        k, piece = connected_components(adj, directed=False)
        pieces += k
        votes = np.zeros((k, N_CLASSES), dtype=np.int64)
        np.add.at(votes, (piece, lab), 1)
        oracle = votes.argmax(axis=1)[piece]
        np.add.at(confusion, (lab, oracle), 1)
    inter = np.diag(confusion).astype(np.float64)
    union = confusion.sum(0) + confusion.sum(1) - inter
    present = confusion.sum(1) > 0
    return pieces, float(100.0 * np.mean(inter[present] / union[present]))


def evaluate_dir(method_dir: Path, graphs, labels, sizes, budgets):
    total = int(sizes.sum())
    zero = {f"oracle_mIoU_{lvl}": 0.0 for lvl in RATIOS}
    info = {"superpoints": {}, "budgets": budgets}
    out = {}
    for lvl in RATIOS:
        f = method_dir / "val" / f"{lvl}.npy"
        try:
            ids = np.load(f, allow_pickle=False)
        except Exception as exc:
            info["status"] = f"failed: cannot read {f.name} ({type(exc).__name__})"
            return zero, info
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or ids.shape[0] != total:
            info["status"] = f"failed: {f.name} must be a 1-D integer array of length {total}"
            return zero, info
        if total and (ids.min() < 0 or ids.max() >= 2**31):
            info["status"] = f"failed: {f.name} ids must lie in [0, 2^31)"
            return zero, info
        pieces, miou = oracle_miou(ids.astype(np.int64), graphs, labels, sizes)
        info["superpoints"][lvl] = pieces
        if pieces > budgets[lvl]:
            info["status"] = f"failed: {lvl} has {pieces} superpoints > budget {budgets[lvl]}"
            return zero, info
        out[f"oracle_mIoU_{lvl}"] = round(miou, 2)
    info["status"] = "ok"
    return out, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-root", default=str(ROOT / "predictions"))
    ap.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    args = ap.parse_args()

    rooms, graphs, labels, sizes = load_validation()
    budgets = {lvl: int(sizes.sum()) // r for lvl, r in RATIOS.items()}
    root = Path(args.predictions_root)
    methods = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))) \
        if root.is_dir() else []
    if SLOT not in methods:
        methods.append(SLOT)
    results, diags = {}, {}
    for m in methods:
        results[m], diags[m] = evaluate_dir(root / m, graphs, labels, sizes, budgets)
        print(f"[val] {m}: {results[m]} {diags[m]}", flush=True)
    payload = {
        "experiments": {EXPERIMENT: {"slice": "train", "results": results}},
        "_metadata": {"slice": "val", "rooms": len(rooms), "voxels": int(sizes.sum()),
                      "budgets": budgets, "voxels_per_superpoint": RATIOS, "diagnostics": diags},
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out)
    print(f"[val] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
