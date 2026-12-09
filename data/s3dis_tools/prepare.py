#!/usr/bin/env python3
"""Voxelize the extracted S3DIS rooms into compact per-room arrays.

Input (written by scripts/download.sh):
  data/downloads/s3dis/raw/Area_{1,2,3,4,6}/<room>/Annotations/*.txt  (labelled)
  data/downloads/s3dis/raw/Area_5/<room>/<room>.txt                    (unlabelled)

Output:
  data/downloads/s3dis_vox/<Area>/<room>.npz with
    coords (int16 N x 3), origin (int64 3), rgb (uint8 N x 3), npts (int32 N)
    and, for the labelled areas only, labels (uint8 N)
  data/downloads/s3dis_vox/manifest.json  (voxel counts and coordinate digests)

Area 5 is the held-out test fold: only its unlabelled room clouds are on the
method side. Its labels never pass through this script.

Usage: python3 -m data.s3dis_tools.prepare [--workers N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.s3dis_tools.voxelize import (  # noqa: E402
    class_id_from_annotation,
    coords_digest,
    parse_xyzrgb,
    voxelize,
)

RAW = ROOT / "data" / "downloads" / "s3dis" / "raw"
OUT = ROOT / "data" / "downloads" / "s3dis_vox"
SPLITS = ROOT / "data" / "splits.json"


def _room_tasks() -> list[tuple[str, bool]]:
    splits = json.loads(SPLITS.read_text())
    tasks = [(r, True) for r in splits["train"] + splits["val"]]
    tasks += [(r, False) for r in splits["test"]]
    return tasks


def _process(task: tuple[str, bool]) -> dict:
    name, labelled = task
    area, room = name.split("/")
    out = OUT / area / f"{room}.npz"
    if out.exists():
        d = np.load(out)
        return {"room": name, "n": int(d["coords"].shape[0]),
                "digest": coords_digest(d["coords"], d["origin"]), "labelled": labelled}
    room_dir = RAW / area / room
    if labelled:
        pts, labs = [], []
        for f in sorted((room_dir / "Annotations").glob("*.txt")):
            arr = parse_xyzrgb(f.read_bytes())
            if arr.shape[0] == 0:
                continue
            pts.append(arr)
            labs.append(np.full(arr.shape[0], class_id_from_annotation(f.stem), dtype=np.int64))
        if not pts:
            raise RuntimeError(f"no annotation points for {name}")
        vox = voxelize(np.concatenate(pts), np.concatenate(labs))
    else:
        arr = parse_xyzrgb((room_dir / f"{room}.txt").read_bytes())
        vox = voxelize(arr)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".npz.tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **vox)
    os.replace(tmp, out)
    return {"room": name, "n": int(vox["coords"].shape[0]),
            "digest": coords_digest(vox["coords"], vox["origin"]), "labelled": labelled}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = ap.parse_args()
    if not RAW.is_dir():
        raise SystemExit(f"{RAW} not found: run scripts/download.sh first")
    tasks = _room_tasks()
    # largest rooms first for better load balance
    def size(t):
        area, room = t[0].split("/")
        d = RAW / area / room
        if t[1]:
            return sum(f.stat().st_size for f in (d / "Annotations").glob("*.txt"))
        return (d / f"{room}.txt").stat().st_size
    tasks.sort(key=size, reverse=True)
    results = []
    with Pool(max(1, args.workers)) as pool:
        for i, r in enumerate(pool.imap_unordered(_process, tasks, chunksize=1)):
            results.append(r)
            if (i + 1) % 20 == 0 or i + 1 == len(tasks):
                print(f"[prepare] {i + 1}/{len(tasks)} rooms", flush=True)
    results.sort(key=lambda r: r["room"])
    manifest = {"voxel_size_m": 0.03, "rooms": {r["room"]: r for r in results}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for split in ("train", "val", "test"):
        names = json.loads(SPLITS.read_text())[split]
        n = sum(manifest["rooms"][r]["n"] for r in names)
        print(f"[prepare] {split}: {len(names)} rooms, {n} voxels")


if __name__ == "__main__":
    main()
