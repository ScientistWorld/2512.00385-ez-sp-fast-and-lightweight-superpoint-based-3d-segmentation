"""Disk cache for data.s3dis_tools.s3dis.load_room (red-team speed-up only).

The gym's loader re-parses every annotation text file on every call, and the
reference training loop reloads each training room every epoch. This wrapper
parses a room once with the gym's own loader (max_points=None), stores the
full arrays as .npy, and then applies exactly the same seeded subsampling as
the original function. Returned arrays are bit-identical to the original.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

import data.s3dis_tools.s3dis as s3

_ORIG_LOAD_ROOM = s3.load_room
CACHE = Path(os.environ.get("REDTEAM_CACHE", "/home/user/redteam/_cache"))


def _full_arrays(room_dir: Path):
    room_dir = Path(room_dir)
    d = CACHE / f"{room_dir.parent.name}__{room_dir.name}"
    if (d / "done").exists():
        return (
            np.load(d / "xyz.npy"),
            np.load(d / "rgb.npy"),
            np.load(d / "labels.npy"),
        )
    room = _ORIG_LOAD_ROOM(room_dir, max_points=None)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "xyz.npy", room.xyz)
    np.save(d / "rgb.npy", room.rgb)
    np.save(d / "labels.npy", room.labels)
    (d / "done").write_text("ok\n")
    return room.xyz, room.rgb, room.labels


def cached_load_room(room_dir: Path, max_points: int | None = None, seed: int = 0) -> s3.RoomCloud:
    room_dir = Path(room_dir)
    xyz, rgb, labels = _full_arrays(room_dir)
    if max_points is not None and xyz.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(xyz.shape[0], size=max_points, replace=False)
        idx.sort()
        xyz, rgb, labels = xyz[idx], rgb[idx], labels[idx]
    return s3.RoomCloud(
        room_id=f"{room_dir.parent.name}_{room_dir.name}",
        xyz=xyz.astype(np.float32),
        rgb=rgb.astype(np.float32),
        labels=labels.astype(np.int64),
    )


def install(*modules) -> None:
    """Point `load_room` in the given modules (and the data module) at the cache."""
    s3.load_room = cached_load_room
    for mod in modules:
        if hasattr(mod, "load_room"):
            mod.load_room = cached_load_room
