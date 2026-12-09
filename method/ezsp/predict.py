#!/usr/bin/env python3
"""Partition the val and test rooms with EZ-SP and write the submission.

Per room: embed every 3 cm voxel with the trained CNN, build the 8-NN graph,
and run the greedy contour-prior merge with the paper's lambda = 0.02 and
minimum size 5 (level 1). The level-1 component graphs of all rooms of the
split are then merged hierarchically (fine -> mid -> coarse), each level
choosing the smallest minimum superpoint size that fits the level's budget.

Writes predictions/<method>/<split>/{fine,mid,coarse}.npy and stats.

Usage:
  python3 -m method.ezsp.predict --method ezsp --checkpoint checkpoints/ezsp/seed0/model.pt
  python3 -m method.ezsp.predict --method ezsp_handcrafted --features handcrafted
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.s3dis_tools.benchmark import LEVELS, budget, load_room, split_rooms  # noqa: E402
from method.ezsp.features import IN_DIMS, cnn_input, handcrafted_features  # noqa: E402
from method.ezsp.graph import OFFSETS_3x3x3, knn_edges, neighbor_table  # noqa: E402
from method.ezsp.model import TransitionCNN, parameter_count  # noqa: E402
from method.ezsp.partition import concat_graphs, fit_budget, merge, voxel_graph  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="ezsp")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--features", choices=["cnn", "handcrafted"], default="cnn")
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--reg", type=float, default=0.02)
    p.add_argument("--min-size", type=int, default=5)
    p.add_argument("--knn", type=int, default=8)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--input", choices=["rgb", "rgb_geo"], default=None,
                   help="CNN input; default: the one recorded in the checkpoint's config.json, else rgb")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pred-root", default=str(ROOT / "predictions"))
    return p


@torch.no_grad()
def partition_split(split: str, embed, args, dev) -> tuple[dict, dict]:
    names = split_rooms(split)
    graphs, assigns = [], []
    t0 = time.time()
    n_vox = 0
    for name in names:
        r = load_room(name)
        coords = torch.from_numpy(r["coords"]).long().to(dev)
        rgb = torch.from_numpy(r["rgb"]).float().div_(255.0).to(dev)
        nbr = neighbor_table(coords, OFFSETS_3x3x3)
        emb = embed(coords, rgb, nbr)
        u, v = knn_edges(coords, k=args.knn, nbr26=nbr[:, 1:])
        a1, g1 = merge(voxel_graph(emb, u, v), args.reg, args.min_size)
        graphs.append(g1)
        assigns.append(a1)
        n_vox += coords.shape[0]
    g, offs = concat_graphs(graphs)
    cur = torch.cat([a + o for a, o in zip(assigns, offs)])
    stats = {"rooms": len(names), "voxels": n_vox, "level1_count": g.n,
             "level1_seconds": round(time.time() - t0, 1)}
    out = {}
    for level in ("fine", "mid", "coarse"):
        b = budget(split, level)
        a, g, info = fit_budget(g, b, args.reg)
        cur = a[cur]
        out[level] = cur.cpu().numpy().astype(np.int32)
        stats[level] = {"budget": b, **info}
        print(f"[predict] {split} {level}: {info['count']} superpoints (budget {b}, "
              f"min_size {info['min_size']})", flush=True)
    assert set(out) == set(LEVELS)
    return out, stats


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = {"method": args.method, "features": args.features, "reg": args.reg,
            "min_size_level1": args.min_size, "knn": args.knn}
    if args.features == "cnn":
        if args.input is None:
            cfg = Path(args.checkpoint).with_name("config.json") if args.checkpoint else None
            args.input = (json.loads(cfg.read_text()).get("input", "rgb")
                          if cfg is not None and cfg.exists() else "rgb")
        info["input"] = args.input
        model = TransitionCNN(in_dim=IN_DIMS[args.input], width=args.width, out_dim=32,
                              depth=args.depth).to(dev)
        if args.checkpoint:
            model.load_state_dict(torch.load(args.checkpoint, map_location=dev))
        model.eval()
        info["parameters"] = parameter_count(model)
        info["checkpoint"] = args.checkpoint

        def embed(coords, rgb, nbr):
            return model(cnn_input(coords, rgb, args.input), nbr)
    else:
        info["parameters"] = 0

        def embed(coords, rgb, nbr):
            return handcrafted_features(coords, rgb)

    root = Path(args.pred_root) / args.method
    for split in args.splits:
        levels, stats = partition_split(split, embed, args, dev)
        d = root / split
        d.mkdir(parents=True, exist_ok=True)
        for level, ids in levels.items():
            np.save(d / f"{level}.npy", ids)
        (root / f"stats_{split}.json").write_text(json.dumps({**info, **stats}, indent=1))
    print(f"[predict] wrote {root}", flush=True)


if __name__ == "__main__":
    main()
