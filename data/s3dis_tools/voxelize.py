"""Parse S3DIS text clouds and voxelize them on the paper's 3 cm grid.

Pure numpy, no dependency on method/. Used by data preparation (method-visible
inputs) and by the offline builder of the hidden-test assets, so both sides
produce bit-identical voxel coordinates from the same text.

Voxel grid: absolute grid ``floor(xyz / 0.03)``; per room the integer
coordinates are stored relative to the room's minimum grid cell (``origin``),
sorted by the linear key ``x << 24 | y << 12 | z`` (each axis < 4096 cells).
"""

from __future__ import annotations

import hashlib
import warnings

import numpy as np

VOXEL_SIZE = 0.03
AXIS_BITS = 12
AXIS_MAX = 1 << AXIS_BITS  # 4096 cells = 122.88 m per axis

CLASS_NAMES = [
    "ceiling", "floor", "wall", "beam", "column", "window", "door",
    "chair", "table", "bookcase", "sofa", "board", "clutter",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)


def class_id_from_annotation(stem: str) -> int:
    """`chair_12` -> 7. Unknown classes (e.g. `stairs`) map to clutter."""
    return CLASS_TO_ID.get(stem.split("_")[0], CLASS_TO_ID["clutter"])


def parse_xyzrgb(raw: bytes) -> np.ndarray:
    """Parse an S3DIS ``x y z r g b`` text file into a float64 (N, 6) array.

    Fast path: numpy's C text parser. If the file contains a corrupted token
    (S3DIS has a few), fall back to a tolerant line parser that skips bad
    lines. The result is deterministic for a given byte string.
    """
    text = raw.decode("latin-1")
    n_newlines = text.count("\n")
    arr = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            arr = np.fromstring(text, dtype=np.float64, sep=" ")
        except ValueError:
            arr = None
    if arr is not None and arr.size % 6 == 0 and arr.size // 6 >= n_newlines - 2:
        return arr.reshape(-1, 6)
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        try:
            rows.append([float(v) for v in parts[:6]])
        except ValueError:
            continue
    return np.asarray(rows, dtype=np.float64).reshape(-1, 6)


def grid_cells(xyz: np.ndarray) -> np.ndarray:
    return np.floor(xyz / VOXEL_SIZE).astype(np.int64)


def linear_key(rel: np.ndarray) -> np.ndarray:
    rel = rel.astype(np.int64)
    return (rel[:, 0] << (2 * AXIS_BITS)) | (rel[:, 1] << AXIS_BITS) | rel[:, 2]


def key_to_coords(key: np.ndarray) -> np.ndarray:
    mask = AXIS_MAX - 1
    return np.stack(
        [(key >> (2 * AXIS_BITS)) & mask, (key >> AXIS_BITS) & mask, key & mask], axis=1
    ).astype(np.int16)


def voxelize(points: np.ndarray, labels: np.ndarray | None = None) -> dict:
    """Voxelize (N, 6) xyzrgb points. Returns coords (int16, sorted), origin,
    mean rgb (uint8), raw point count per voxel and, if labels are given, the
    per-voxel majority label (uint8)."""
    cells = grid_cells(points[:, :3])
    origin = cells.min(axis=0)
    rel = cells - origin
    if rel.max() >= AXIS_MAX:
        raise ValueError(f"room extent {rel.max(axis=0)} exceeds {AXIS_MAX} cells")
    key = linear_key(rel)
    uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    n = uniq.shape[0]
    rgb = np.stack(
        [np.bincount(inv, weights=points[:, 3 + c], minlength=n) for c in range(3)], axis=1
    ) / counts[:, None]
    out = {
        "coords": key_to_coords(uniq),
        "origin": origin.astype(np.int64),
        "rgb": np.clip(np.rint(rgb), 0, 255).astype(np.uint8),
        "npts": counts.astype(np.int32),
    }
    if labels is not None:
        hist = np.bincount(
            inv * NUM_CLASSES + labels.astype(np.int64), minlength=n * NUM_CLASSES
        ).reshape(n, NUM_CLASSES)
        out["labels"] = hist.argmax(axis=1).astype(np.uint8)
    return out


def coords_digest(coords: np.ndarray, origin: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(coords, dtype=np.int16).tobytes())
    h.update(np.ascontiguousarray(origin, dtype=np.int64).tobytes())
    return h.hexdigest()
