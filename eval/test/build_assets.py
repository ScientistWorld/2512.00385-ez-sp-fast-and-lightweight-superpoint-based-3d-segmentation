#!/usr/bin/env python3
"""Offline builder of the hidden-test assets (run once by the gym builder).

Reads S3DIS Area 5 straight from the original archive
(Stanford3dDataset_v1.2.zip): the unlabelled room clouds define the
canonical 3 cm voxels (identical to what data/s3dis_tools/prepare.py gives
the method), and the per-object annotation files give each voxel its majority
label. Voxels not covered by any annotation get label 255 (ignored).

Writes eval/test/assets/area5_test.npz: room names, voxel counts, room grid
origins, delta-encoded voxel keys (for the evaluator's adjacency), voxel
labels and coordinate digests. The hidden evaluator needs nothing else.

Usage:
  python3 eval/test/build_assets.py --zip <Stanford3dDataset_v1.2.zip>
  python3 eval/test/build_assets.py --check-inputs   # digests vs data/ inputs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.s3dis_tools.voxelize import (  # noqa: E402
    AXIS_MAX,
    NUM_CLASSES,
    class_id_from_annotation,
    coords_digest,
    grid_cells,
    linear_key,
    parse_xyzrgb,
    voxelize,
)

ASSETS = Path(__file__).resolve().parent / "assets" / "area5_test.npz"
PREFIX = "Stanford3dDataset_v1.2/"
IGNORE = 255
_ZIP = None


def _init(zip_path: str) -> None:
    global _ZIP
    _ZIP = zipfile.ZipFile(zip_path)


def _build_room(name: str) -> dict:
    area, room = name.split("/")
    members = _ZIP.namelist()
    room_txt = f"{PREFIX}{area}/{room}/{room}.txt"
    vox = voxelize(parse_xyzrgb(_ZIP.read(room_txt)))
    coords, origin = vox["coords"], vox["origin"]
    keys = linear_key(coords.astype(np.int64))  # sorted (np.unique order)
    n = keys.shape[0]
    hist = np.zeros(n * NUM_CLASSES, dtype=np.int64)
    ann_prefix = f"{PREFIX}{area}/{room}/Annotations/"
    for m in sorted(x for x in members if x.startswith(ann_prefix) and x.endswith(".txt")):
        arr = parse_xyzrgb(_ZIP.read(m))
        if arr.shape[0] == 0:
            continue
        cls = class_id_from_annotation(Path(m).stem)
        rel = grid_cells(arr[:, :3]) - origin
        ok = np.all((rel >= 0) & (rel < AXIS_MAX), axis=1)
        k = linear_key(rel[ok])
        pos = np.minimum(np.searchsorted(keys, k), n - 1)
        hit = keys[pos] == k
        hist += np.bincount(pos[hit] * NUM_CLASSES + cls, minlength=n * NUM_CLASSES)
    hist = hist.reshape(n, NUM_CLASSES)
    labels = hist.argmax(axis=1).astype(np.uint8)
    labels[hist.sum(axis=1) == 0] = IGNORE
    diff = np.diff(keys, prepend=keys[0])
    return {
        "room": name, "n": n, "origin": origin, "first_key": int(keys[0]),
        "diff": diff.astype(np.int64), "labels": labels,
        "digest": coords_digest(coords, origin),
        "ignored": int((labels == IGNORE).sum()),
    }


def build(zip_path: str, workers: int) -> None:
    rooms = json.loads((ROOT / "data" / "splits.json").read_text())["test"]
    with Pool(max(1, workers), initializer=_init, initargs=(zip_path,)) as pool:
        res = pool.map(_build_room, rooms, chunksize=1)
    by = {r["room"]: r for r in res}
    res = [by[r] for r in rooms]
    ASSETS.parent.mkdir(parents=True, exist_ok=True)
    tmp = ASSETS.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        rooms=np.array(rooms),
        n_voxels=np.array([r["n"] for r in res], dtype=np.int64),
        origins=np.stack([r["origin"] for r in res]).astype(np.int64),
        first_key=np.array([r["first_key"] for r in res], dtype=np.int64),
        key_diff=np.concatenate([r["diff"] for r in res]),
        labels=np.concatenate([r["labels"] for r in res]),
        digests=np.array([r["digest"] for r in res]),
    )
    os.replace(tmp, ASSETS)
    total = sum(r["n"] for r in res)
    ign = sum(r["ignored"] for r in res)
    print(f"[build_assets] {len(rooms)} rooms, {total} voxels, {ign} unlabelled voxels; "
          f"{ASSETS} = {ASSETS.stat().st_size / 1e6:.1f} MB")


def check_inputs() -> None:
    d = np.load(ASSETS, allow_pickle=False)
    manifest = json.loads((ROOT / "data/downloads/s3dis_vox/manifest.json").read_text())["rooms"]
    bad = []
    for room, n, dig in zip(d["rooms"], d["n_voxels"], d["digests"]):
        m = manifest.get(str(room))
        if m is None or int(m["n"]) != int(n) or m["digest"] != str(dig):
            bad.append(str(room))
    if bad:
        raise SystemExit(f"[build_assets] method-side Area 5 inputs do not match the test assets: {bad[:5]} ...")
    print(f"[build_assets] method-side Area 5 inputs match the test assets ({len(d['rooms'])} rooms)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=None)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--check-inputs", action="store_true")
    a = ap.parse_args()
    if a.zip:
        build(a.zip, a.workers)
    if a.check_inputs:
        check_inputs()
