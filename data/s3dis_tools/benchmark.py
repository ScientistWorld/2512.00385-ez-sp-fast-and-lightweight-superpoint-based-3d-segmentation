"""Method-facing helpers for the S3DIS superpoint-partition benchmark.

Everything here is a convenience mirror of the public protocol; the scored
numbers are recomputed independently by eval/.

Splits (data/splits.json):
  train - 163 labelled rooms of Areas 1-4, 6
  val   - 41 labelled rooms of Areas 1-4, 6 (visible evaluation, eval/train)
  test  - the 68 rooms of Area 5 (hidden evaluation, labels not shipped)

Submission: for each split in (val, test) and each budget level in
LEVELS, write ``predictions/<method>/<split>/<level>.npy``: a 1-D integer
array with one superpoint id per voxel, rooms concatenated in the split's
room order and voxels in each room's stored order. Ids only need to be
unique within a room. A superpoint is counted once per 26-connected piece.
The number of pieces over the whole split must not exceed
``budget(split, level) = n_voxels(split) // BUDGET_RATIO[level]``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VOX_ROOT = ROOT / "data" / "downloads" / "s3dis_vox"
SPLITS_FILE = ROOT / "data" / "splits.json"
VOXEL_SIZE = 0.03
LEVELS = ("coarse", "mid", "fine")
# average number of voxels per superpoint at each budget level
BUDGET_RATIO = {"coarse": 1080, "mid": 360, "fine": 120}
NUM_CLASSES = 13

_OFFSETS13 = [
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) > (0, 0, 0)
]


def split_rooms(split: str) -> list[str]:
    return json.loads(SPLITS_FILE.read_text())[split]


def load_room(name: str) -> dict:
    """Return coords (int32 N x 3, >= 0), xyz (float32 voxel centres, metres),
    rgb (uint8 N x 3) and labels (uint8 N, train/val rooms only)."""
    d = np.load(VOX_ROOT / f"{name}.npz")
    coords = d["coords"].astype(np.int32)
    origin = d["origin"].astype(np.int64)
    xyz = ((coords + origin).astype(np.float64) + 0.5) * VOXEL_SIZE
    out = {
        "name": name,
        "coords": coords,
        "xyz": xyz.astype(np.float32),
        "rgb": d["rgb"],
    }
    if "labels" in d.files:
        out["labels"] = d["labels"]
    return out


def split_sizes(split: str) -> list[int]:
    manifest = json.loads((VOX_ROOT / "manifest.json").read_text())["rooms"]
    return [int(manifest[r]["n"]) for r in split_rooms(split)]


def budget(split: str, level: str) -> int:
    return int(sum(split_sizes(split)) // BUDGET_RATIO[level])


def neighbor_pairs(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All 26-adjacent voxel pairs (each unordered pair once)."""
    c = coords.astype(np.int64) + 1
    key = (c[:, 0] << 26) | (c[:, 1] << 13) | c[:, 2]
    order = np.argsort(key, kind="stable")
    skey = key[order]
    src, dst = [], []
    for dx, dy, dz in _OFFSETS13:
        nk = ((c[:, 0] + dx) << 26) | ((c[:, 1] + dy) << 13) | (c[:, 2] + dz)
        pos = np.minimum(np.searchsorted(skey, nk), len(skey) - 1)
        hit = skey[pos] == nk
        src.append(np.flatnonzero(hit))
        dst.append(order[pos[hit]])
    return np.concatenate(src), np.concatenate(dst)


def count_superpoints(coords: np.ndarray, super_index: np.ndarray, pairs=None) -> int:
    """Number of 26-connected pieces of the superpoints of ONE room."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    src, dst = pairs if pairs is not None else neighbor_pairs(coords)
    same = super_index[src] == super_index[dst]
    n = coords.shape[0]
    g = coo_matrix((np.ones(int(same.sum()), dtype=np.int8), (src[same], dst[same])), shape=(n, n))
    ncomp, _ = connected_components(g, directed=False)
    return int(ncomp)


def write_prediction(method: str, split: str, level: str, super_index: np.ndarray,
                     root: Path | None = None) -> Path:
    root = Path(root) if root is not None else ROOT / "predictions"
    out = root / method / split / f"{level}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.ascontiguousarray(super_index, dtype=np.int32))
    return out
