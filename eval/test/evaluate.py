#!/usr/bin/env python3
"""Hidden test: superpoint-partition purity on S3DIS Area 5 at fixed budgets.

Self-contained: it reads only the committed assets in eval/test/assets/
(Area 5 voxel coordinates and labels) and the partitions each method wrote
under predictions/<method>/test/<level>.npy. It never imports method/ or
data/, never trusts a number a method wrote, and recomputes everything:

* superpoints are counted as 26-connected pieces of each submitted id, per
  room, over the fixed 3 cm voxels;
* the total count over Area 5 must not exceed the level's budget;
* each piece gets its majority ground-truth label (oracle) and the resulting
  dense labels give the oracle mIoU over all labelled voxels.

A missing, malformed or over-budget level fails the whole run: every scored
metric of the method gets its worst value (0.0). Every directory under
predictions/ is scored, and the method slot `ezsp` is always reported
(worst values when absent).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

EXPERIMENT = "s3dis_partition_area5"
# average number of voxels per superpoint allowed at each level
LEVEL_RATIOS = {"coarse": 1080, "mid": 360, "fine": 120}
METRIC_NAMES = {lvl: f"oracle_mIoU_{lvl}" for lvl in LEVEL_RATIOS}
NUM_CLASSES = 13
IGNORE = 255
WORST = 0.0
ALWAYS_SCORED = ("ezsp",)
MAX_ID = 2**31 - 1
ASSETS = Path(__file__).resolve().parent / "assets" / "area5_test.npz"
_OFFSETS13 = [
    (dx, dy, dz)
    for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
    if (dx, dy, dz) > (0, 0, 0)
]


class Rejected(Exception):
    pass


class TestSet:
    def __init__(self, path: Path):
        d = np.load(path, allow_pickle=False)
        self.rooms = [str(r) for r in d["rooms"]]
        self.sizes = d["n_voxels"].astype(np.int64)
        self.labels = d["labels"].astype(np.int64)
        self.bounds = np.concatenate([[0], np.cumsum(self.sizes)])
        self.n_total = int(self.bounds[-1])
        first_key = d["first_key"].astype(np.int64)
        key_diff = d["key_diff"].astype(np.int64)
        self.budgets = {lvl: self.n_total // r for lvl, r in LEVEL_RATIOS.items()}
        self.pairs = []
        for i in range(len(self.rooms)):
            a, b = self.bounds[i], self.bounds[i + 1]
            keys = first_key[i] + np.cumsum(key_diff[a:b])
            self.pairs.append(_adjacent_pairs(keys))
        if self.labels.shape[0] != self.n_total:
            raise RuntimeError("corrupt test assets")


def _adjacent_pairs(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = 4095
    x = ((keys >> 24) & m) + 1
    y = ((keys >> 12) & m) + 1
    z = (keys & m) + 1
    k2 = (x << 26) | (y << 13) | z
    order = np.argsort(k2, kind="stable")
    sk = k2[order]
    src, dst = [], []
    for dx, dy, dz in _OFFSETS13:
        q = ((x + dx) << 26) | ((y + dy) << 13) | (z + dz)
        pos = np.minimum(np.searchsorted(sk, q), sk.shape[0] - 1)
        hit = sk[pos] == q
        src.append(np.flatnonzero(hit).astype(np.int32))
        dst.append(order[pos[hit]].astype(np.int32))
    return np.concatenate(src), np.concatenate(dst)


def _load_level(path: Path, n_total: int) -> np.ndarray:
    if not path.is_file():
        raise Rejected(f"missing {path.name}")
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:  # pickled objects, corrupt files, ...
        raise Rejected(f"unreadable {path.name}: {type(exc).__name__}")
    if not isinstance(arr, np.ndarray) or arr.ndim != 1:
        raise Rejected(f"{path.name}: expected a 1-D array")
    if arr.dtype.kind not in "iu":
        raise Rejected(f"{path.name}: integer superpoint ids required, got {arr.dtype}")
    if arr.shape[0] != n_total:
        raise Rejected(f"{path.name}: {arr.shape[0]} ids for {n_total} voxels")
    if arr.shape[0] and (int(arr.min()) < 0 or int(arr.max()) > MAX_ID):
        raise Rejected(f"{path.name}: ids must lie in [0, 2^31)")
    return arr.astype(np.int64)


def _score_level(ts: TestSet, ids: np.ndarray) -> tuple[int, float]:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    conf = np.zeros(NUM_CLASSES * NUM_CLASSES, dtype=np.int64)
    count = 0
    for i in range(len(ts.rooms)):
        a, b = ts.bounds[i], ts.bounds[i + 1]
        n = int(b - a)
        sid = ids[a:b]
        lab = ts.labels[a:b]
        src, dst = ts.pairs[i]
        same = sid[src] == sid[dst]
        g = coo_matrix((np.ones(int(same.sum()), dtype=np.int8), (src[same], dst[same])), shape=(n, n))
        ncomp, comp = connected_components(g, directed=False)
        count += int(ncomp)
        valid = lab != IGNORE
        hist = np.bincount(comp[valid] * NUM_CLASSES + lab[valid],
                           minlength=ncomp * NUM_CLASSES).reshape(ncomp, NUM_CLASSES)
        majority = hist.argmax(axis=1)
        conf += np.bincount(lab[valid] * NUM_CLASSES + majority[comp[valid]],
                            minlength=NUM_CLASSES * NUM_CLASSES)
    cm = conf.reshape(NUM_CLASSES, NUM_CLASSES).astype(np.float64)
    tp = np.diag(cm)
    gt = cm.sum(axis=1)
    pred = cm.sum(axis=0)
    seen = gt > 0
    iou = tp[seen] / (gt[seen] + pred[seen] - tp[seen])
    return count, float(100.0 * iou.mean())


def score_method(ts: TestSet, method_dir: Path) -> tuple[dict, dict]:
    diag = {"status": "ok", "superpoints": {}, "budgets": dict(ts.budgets)}
    try:
        if not method_dir.is_dir():
            raise Rejected("no prediction directory")
        levels = {lvl: _load_level(method_dir / "test" / f"{lvl}.npy", ts.n_total)
                  for lvl in LEVEL_RATIOS}
        values = {}
        for lvl, ids in levels.items():
            count, miou = _score_level(ts, ids)
            diag["superpoints"][lvl] = count
            if count > ts.budgets[lvl]:
                raise Rejected(f"{lvl}: {count} superpoints exceed the budget {ts.budgets[lvl]}")
            if not np.isfinite(miou) or miou < 0.0 or miou > 100.0:
                raise Rejected(f"{lvl}: impossible score {miou}")
            values[METRIC_NAMES[lvl]] = round(miou, 2)
        return values, diag
    except Rejected as exc:
        diag["status"] = "failed"
        diag["reason"] = str(exc)
    except Exception as exc:  # never let one method abort the test
        diag["status"] = "failed"
        diag["reason"] = f"evaluator error: {type(exc).__name__}: {exc}"
        traceback.print_exc()
    return {METRIC_NAMES[lvl]: WORST for lvl in LEVEL_RATIOS}, diag


def discover_methods(pred_root: Path) -> list[str]:
    names = []
    if pred_root.is_dir():
        names = sorted(p.name for p in pred_root.iterdir()
                       if p.is_dir() and not p.name.startswith((".", "_")))
    for m in ALWAYS_SCORED:
        if m not in names:
            names.append(m)
    return names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions-root", default="/home/user/predictions")
    ap.add_argument("--output", default="/home/user/scoring/scores_test.json")
    args = ap.parse_args(argv)

    ts = TestSet(ASSETS)
    pred_root = Path(args.predictions_root)
    results, diagnostics = {}, {}
    for name in discover_methods(pred_root):
        values, diag = score_method(ts, pred_root / name)
        results[name] = values
        diagnostics[name] = diag
        print(f"[test] {name}: {values} {diag.get('status')} {diag.get('reason', '')} "
              f"superpoints={diag.get('superpoints')}", flush=True)

    out = {
        "experiments": {EXPERIMENT: {"slice": "test", "results": results}},
        "_metadata": {
            "slice": "test",
            "rooms": len(ts.rooms),
            "voxels": ts.n_total,
            "budgets": ts.budgets,
            "voxels_per_superpoint": LEVEL_RATIOS,
            "diagnostics": diagnostics,
        },
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(out, indent=2))
    os.replace(tmp, path)
    print(f"[test] wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
