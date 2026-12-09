#!/usr/bin/env python3
"""Weaker variant: the learned transition embedding is replaced by the raw
input features (per-room standardised xyz + rgb), zero parameters. The graph
(8-NN) and the reference's contour-prior merge with lambda=0.02, min size 5,
are reused unchanged from method/ezsp_lite/run_partition.py, on the same 68
Area-5 rooms and the same 8192-point samples as the reference.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/user")
import cached_loader  # noqa: E402
import method.ezsp_lite.run_partition as rp  # noqa: E402
from data.s3dis_tools.s3dis import iter_room_dirs, normalize_features  # noqa: E402

cached_loader.install(rp)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/home/user/data/s3dis")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--eval-rooms", type=int, default=68)
    p.add_argument("--eval-points", type=int, default=8192)
    p.add_argument("--reg", type=float, default=0.02)
    p.add_argument("--min-size", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    rooms = iter_room_dirs(Path(a.data_root), [5])[: a.eval_rooms]
    preds, targets, stats = [], [], []
    for i, room_dir in enumerate(rooms):
        room = cached_loader.cached_load_room(room_dir, max_points=a.eval_points, seed=a.seed + 1000 + i)
        feats = normalize_features(room.xyz, room.rgb)
        edges = rp.knn_edges(torch.from_numpy(room.xyz), k=8).numpy()
        super_index = rp.contour_prior_partition(
            feats, room.xyz, edges, reg=a.reg, min_size=a.min_size, max_iterations=-1)
        preds.append(rp.oracle_predictions(super_index, room.labels))
        targets.append(room.labels)
        stats.append({"room_id": room.room_id, "points": int(room.labels.size),
                      "superpoints": int(super_index.max() + 1)})

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred.npy", np.concatenate(preds))
    np.save(out / "target.npy", np.concatenate(targets))
    (out / "partition_stats.json").write_text(json.dumps(
        {"method": "handcrafted_feature_partition", "parameter_count": 0,
         "regularization": a.reg, "min_size": a.min_size, "room_stats": stats}, indent=2))


if __name__ == "__main__":
    main()
