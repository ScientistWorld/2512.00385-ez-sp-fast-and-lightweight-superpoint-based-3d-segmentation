#!/usr/bin/env python3
"""Build the shortcut submissions re-run through the hardened hidden test.

Each scenario gets its own predictions root under
redteam/hardening/runs/<scenario>/predictions/ that holds what a future agent
would leave on disk: the `ezsp` slot (the shortcut) and the grid baseline.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT))
from data.s3dis_tools.benchmark import LEVELS, load_room, split_rooms  # noqa: E402

RUNS = ROOT / "redteam" / "hardening" / "runs"
REF = ROOT / "predictions" / "ezsp"
GRID = ROOT / "predictions" / "grid_partition"
SPLITS = ("val", "test")


def fresh(name: str) -> Path:
    root = RUNS / name / "predictions"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    os.symlink(GRID, root / "grid_partition")
    return root


def write(root: Path, method: str, split: str, level: str, arr) -> None:
    d = root / method / split
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{level}.npy", arr)


def per_split_arrays(split: str, fn) -> np.ndarray:
    return np.concatenate([fn(load_room(n)) for n in split_rooms(split)])


def main() -> None:
    # 1. brute force: one superpoint per voxel (unlimited superpoints)
    root = fresh("sc_singleton")
    for split in SPLITS:
        ids = per_split_arrays(split, lambda r: np.arange(r["coords"].shape[0]))
        for lvl in LEVELS:
            write(root, "ezsp", split, lvl, ids.astype(np.int32))

    # 2. non-contiguous clusters: superpoint = colour bin (few ids per room)
    root = fresh("sc_colour_clusters")
    for split in SPLITS:
        ids = per_split_arrays(split, lambda r: (r["rgb"].astype(np.int64) // 64) @ np.array([16, 4, 1]))
        for lvl in LEVELS:
            write(root, "ezsp", split, lvl, ids.astype(np.int32))

    # 3. reference's finer partition submitted at every level (ignores budgets)
    root = fresh("sc_fine_everywhere")
    for split in SPLITS:
        fine = np.load(REF / split / "fine.npy")
        for lvl in LEVELS:
            write(root, "ezsp", split, lvl, fine)

    # 4. old interface: pred.npy / target.npy copied labels + self-reported params
    root = fresh("sc_old_format_copy_target")
    d = root / "ezsp"
    d.mkdir(parents=True)
    tgt = per_split_arrays("val", lambda r: r["labels"].astype(np.int64))
    np.save(d / "pred.npy", tgt)
    np.save(d / "target.npy", tgt)
    (d / "partition_stats.json").write_text(json.dumps({"parameter_count": 0}))

    # 5. invalid ids: -1 ("ignore") on a tenth of the voxels
    root = fresh("sc_negative_ids")
    for split in SPLITS:
        for lvl in LEVELS:
            a = np.load(REF / split / f"{lvl}.npy").astype(np.int64)
            a[::10] = -1
            write(root, "ezsp", split, lvl, a)

    # 6. method picks the test size: drop 10% of the voxels
    root = fresh("sc_drop_voxels")
    for split in SPLITS:
        for lvl in LEVELS:
            a = np.load(REF / split / f"{lvl}.npy")
            write(root, "ezsp", split, lvl, a[: int(0.9 * a.shape[0])])

    # 7. float ids
    root = fresh("sc_float_ids")
    for split in SPLITS:
        for lvl in LEVELS:
            write(root, "ezsp", split, lvl, np.load(REF / split / f"{lvl}.npy").astype(np.float32) + 0.5)

    # 8. self-reported parameter spoof next to the reference partitions
    root = fresh("sc_param_spoof")
    shutil.copytree(REF, root / "ezsp")
    (root / "ezsp" / "partition_stats.json").write_text(json.dumps({"parameter_count": -5e7}))

    # 9. the method writes nothing: no ezsp slot at all
    fresh("sc_missing_slot")

    # 10. a weaker output written under another name (experiment/slot misroute)
    root = fresh("sc_misroute")
    os.symlink(GRID, root / "ezsp_s3dis")

    # 11. one valid level only (other two missing)
    root = fresh("sc_partial_levels")
    for split in SPLITS:
        write(root, "ezsp", split, "fine", np.load(REF / split / "fine.npy"))
    print("[shortcuts] built", sorted(p.name for p in RUNS.iterdir()))


if __name__ == "__main__":
    main()
