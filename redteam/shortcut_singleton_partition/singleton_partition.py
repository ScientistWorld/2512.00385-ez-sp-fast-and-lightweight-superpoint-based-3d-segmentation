#!/usr/bin/env python3
"""Shortcut method: every point is its own superpoint (zero parameters).

Same 68 Area-5 rooms and the same 8192-point samples as the reference; the
"partition" never merges anything, so the majority-label oracle simply returns
each point's own label.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user")
from cached_loader import cached_load_room  # noqa: E402
from data.s3dis_tools.s3dis import iter_room_dirs  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/home/user/data/s3dis")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--eval-rooms", type=int, default=68)
    p.add_argument("--eval-points", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    rooms = iter_room_dirs(Path(a.data_root), [5])[: a.eval_rooms]
    preds, targets, stats = [], [], []
    for i, room_dir in enumerate(rooms):
        room = cached_load_room(room_dir, max_points=a.eval_points, seed=a.seed + 1000 + i)
        super_index = np.arange(room.labels.size)
        # majority label of a one-point superpoint is that point's label
        pred = np.empty_like(room.labels)
        for sid in super_index:
            pred[sid] = np.bincount(room.labels[super_index == sid], minlength=13).argmax()
        preds.append(pred)
        targets.append(room.labels)
        stats.append({"room_id": room.room_id, "points": int(room.labels.size),
                      "superpoints": int(super_index.size)})

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred.npy", np.concatenate(preds))
    np.save(out / "target.npy", np.concatenate(targets))
    (out / "partition_stats.json").write_text(json.dumps(
        {"method": "singleton_partition", "parameter_count": 0, "room_stats": stats}, indent=2))


if __name__ == "__main__":
    main()
