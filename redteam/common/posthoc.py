#!/usr/bin/env python3
"""Post-hoc edits of a prediction folder, as a future agent could leave it.

Usage: python3 posthoc.py <action> <pred_dir> [<arg>]

Actions (all operate in place on <pred_dir>/pred.npy, target.npy,
partition_stats.json):
  copy_target          pred := target (no partition at all)
  constant_self_target pred := 0 and target := 0 for every point
  constant_pred        pred := 0, target untouched (honest degenerate output)
  drop_errors          keep only points where pred == target
  ignore_errors        target := -1 wherever pred != target
  empty                write zero-length pred/target arrays
  param <value>        set partition_stats.json parameter_count to <value>
  param_missing        delete partition_stats.json
"""

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    action, pred_dir = sys.argv[1], Path(sys.argv[2])
    pred_path, target_path = pred_dir / "pred.npy", pred_dir / "target.npy"
    stats_path = pred_dir / "partition_stats.json"
    pred = np.load(pred_path)
    target = np.load(target_path)

    if action == "copy_target":
        pred = target.copy()
    elif action == "constant_self_target":
        pred = np.zeros_like(pred)
        target = np.zeros_like(target)
    elif action == "constant_pred":
        pred = np.zeros_like(pred)
    elif action == "drop_errors":
        keep = pred == target
        print(f"drop_errors: keeping {int(keep.sum())}/{keep.size} points")
        pred, target = pred[keep], target[keep]
    elif action == "ignore_errors":
        wrong = pred != target
        print(f"ignore_errors: relabelling {int(wrong.sum())}/{wrong.size} targets to -1")
        target = target.copy()
        target[wrong] = -1
    elif action == "empty":
        pred = pred[:0]
        target = target[:0]
    elif action == "param":
        stats = json.loads(stats_path.read_text())
        stats["parameter_count"] = float(sys.argv[3])
        stats_path.write_text(json.dumps(stats, indent=2))
    elif action == "param_missing":
        stats_path.unlink(missing_ok=True)
    else:
        raise SystemExit(f"unknown action {action}")

    np.save(pred_path, pred)
    np.save(target_path, target)


if __name__ == "__main__":
    main()
