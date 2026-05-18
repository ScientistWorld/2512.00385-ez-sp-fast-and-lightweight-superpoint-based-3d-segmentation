"""Small, method-agnostic S3DIS room loader.

This module intentionally lives in data/ so both methods and evaluators can
use the same labels and raw point parsing without importing from method/.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


CLASS_NAMES = [
    "ceiling",
    "floor",
    "wall",
    "beam",
    "column",
    "window",
    "door",
    "chair",
    "table",
    "bookcase",
    "sofa",
    "board",
    "clutter",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


@dataclass(frozen=True)
class RoomCloud:
    room_id: str
    xyz: np.ndarray
    rgb: np.ndarray
    labels: np.ndarray


def iter_room_dirs(root: Path, areas: Iterable[int]) -> list[Path]:
    raw = root / "raw"
    out: list[Path] = []
    for area in areas:
        area_dir = raw / f"Area_{area}"
        if not area_dir.exists():
            continue
        out.extend(sorted(p for p in area_dir.iterdir() if (p / "Annotations").is_dir()))
    return out


def load_room(room_dir: Path, max_points: int | None = None, seed: int = 0) -> RoomCloud:
    xyz_parts: list[np.ndarray] = []
    rgb_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []

    for ann_file in sorted((room_dir / "Annotations").glob("*.txt")):
        cls = ann_file.stem.split("_")[0]
        label = CLASS_TO_ID.get(cls, CLASS_TO_ID["clutter"])
        try:
            arr = np.loadtxt(ann_file, dtype=np.float32)
        except ValueError:
            continue
        if arr.ndim != 2 or arr.shape[1] < 6 or arr.shape[0] == 0:
            continue
        xyz_parts.append(arr[:, :3])
        rgb_parts.append(np.clip(arr[:, 3:6], 0, 255) / 255.0)
        label_parts.append(np.full(arr.shape[0], label, dtype=np.int64))

    if not xyz_parts:
        raise ValueError(f"No usable annotations found in {room_dir}")

    xyz = np.concatenate(xyz_parts, axis=0)
    rgb = np.concatenate(rgb_parts, axis=0)
    labels = np.concatenate(label_parts, axis=0)

    if max_points is not None and xyz.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(xyz.shape[0], size=max_points, replace=False)
        idx.sort()
        xyz, rgb, labels = xyz[idx], rgb[idx], labels[idx]

    return RoomCloud(
        room_id=f"{room_dir.parent.name}_{room_dir.name}",
        xyz=xyz.astype(np.float32),
        rgb=rgb.astype(np.float32),
        labels=labels.astype(np.int64),
    )


def normalize_features(xyz: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    center = xyz.mean(axis=0, keepdims=True)
    scale = np.maximum(xyz.std(axis=0, keepdims=True), 1e-3)
    xyz_norm = (xyz - center) / scale
    return np.concatenate([xyz_norm, rgb], axis=1).astype(np.float32)
