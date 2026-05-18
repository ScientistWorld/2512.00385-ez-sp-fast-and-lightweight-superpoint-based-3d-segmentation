#!/usr/bin/env python3
"""Spatial grid partition baseline for S3DIS oracle superpoint quality.

This baseline uses no learned embeddings and no semantic labels when forming
superpoints.  It chooses a voxel size per room to approximately match a target
superpoint budget, then scores the resulting superpoints with the same oracle
majority-label protocol as the EZ-SP partition experiment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.s3dis_tools.s3dis import iter_room_dirs, load_room


def relabel(ids: np.ndarray) -> np.ndarray:
    _, inv = np.unique(ids, return_inverse=True)
    return inv.astype(np.int64)


def grid_ids(xyz: np.ndarray, voxel_size: float) -> np.ndarray:
    shifted = xyz - xyz.min(axis=0, keepdims=True)
    coords = np.floor(shifted / voxel_size).astype(np.int64)
    _, inv = np.unique(coords, axis=0, return_inverse=True)
    return inv.astype(np.int64)


def match_superpoint_budget(xyz: np.ndarray, target_superpoints: int) -> tuple[np.ndarray, float]:
    """Find a voxel size with superpoint count close to the requested budget."""
    span = np.maximum(xyz.max(axis=0) - xyz.min(axis=0), 1e-3)
    lo, hi = 1e-3, float(span.max())
    best_ids = grid_ids(xyz, lo)
    best_size = lo
    best_gap = abs(int(best_ids.max()) + 1 - target_superpoints)

    for _ in range(28):
        mid = (lo + hi) / 2.0
        ids = grid_ids(xyz, mid)
        n_sp = int(ids.max()) + 1
        gap = abs(n_sp - target_superpoints)
        if gap < best_gap:
            best_ids, best_size, best_gap = ids, mid, gap
        if n_sp > target_superpoints:
            lo = mid
        else:
            hi = mid

    return relabel(best_ids), best_size


def oracle_predictions(super_index: np.ndarray, labels: np.ndarray) -> np.ndarray:
    pred = np.empty_like(labels)
    for sid in np.unique(super_index):
        mask = super_index == sid
        pred[mask] = np.bincount(labels[mask], minlength=13).argmax()
    return pred


def run(args: argparse.Namespace) -> None:
    data_root = Path(args.data_root)
    eval_rooms = iter_room_dirs(data_root, [5])[: args.eval_rooms]
    if not eval_rooms:
        raise SystemExit(f"S3DIS Area 5 rooms not found under {data_root}/raw")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_pred, all_target = [], []
    room_stats = []
    for i, room_dir in enumerate(eval_rooms):
        room = load_room(room_dir, max_points=args.eval_points, seed=args.seed + 1000 + i)
        super_index, voxel_size = match_superpoint_budget(room.xyz, args.target_superpoints)
        pred = oracle_predictions(super_index, room.labels)
        all_pred.append(pred)
        all_target.append(room.labels)
        room_stats.append(
            {
                "room_id": room.room_id,
                "points": int(room.labels.size),
                "superpoints": int(super_index.max() + 1),
                "voxel_size": float(voxel_size),
            }
        )

    np.save(out_dir / "pred.npy", np.concatenate(all_pred))
    np.save(out_dir / "target.npy", np.concatenate(all_target))
    with open(out_dir / "partition_stats.json", "w") as f:
        json.dump(
            {
                "method": "grid_partition",
                "target_superpoints": args.target_superpoints,
                "eval_rooms": [str(p) for p in eval_rooms],
                "room_stats": room_stats,
            },
            f,
            indent=2,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/home/user/data/s3dis")
    parser.add_argument("--output-dir", default="/home/user/predictions/grid_partition_area5")
    parser.add_argument("--eval-rooms", type=int, default=4)
    parser.add_argument("--eval-points", type=int, default=4096)
    parser.add_argument("--target-superpoints", type=int, default=430)
    parser.add_argument("--seed", type=int, default=0)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
