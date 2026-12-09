#!/usr/bin/env python3
"""Train the EZ-SP transition embedding (paper Sec. III-A, IV-A, A-4).

Defaults follow the paper / official S3DIS config: 3-layer sparse CNN of
width 32 on colour, 8-NN graph, tau = 1, rho_intra = 0.1, binary focal loss
(gamma = 1), Adam lr 1e-4, weight decay 1e-4, no scheduler, 4 spherical
crops of radius 7 m per step for 4500 steps (official: 900 epochs x 5
training clouds, 4 radius-7 m subgraphs each). Training uses only the
`train` rooms of data/splits.json (the `val` rooms are left for the visible
evaluation; Area 5 is never touched).

Usage: python3 -m method.ezsp.train --out checkpoints/ezsp/seed0 --seed 0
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

from data.s3dis_tools.benchmark import load_room, split_rooms, VOXEL_SIZE  # noqa: E402
from method.ezsp.graph import OFFSETS_3x3x3, knn_edges, neighbor_table  # noqa: E402
from method.ezsp.features import cnn_input  # noqa: E402
from method.ezsp.loss import transition_loss  # noqa: E402
from method.ezsp.model import TransitionCNN, parameter_count  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=4500)
    p.add_argument("--crops-per-step", type=int, default=4)
    p.add_argument("--crop-radius", type=float, default=7.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--rho-intra", type=float, default=0.1)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--knn", type=int, default=8)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--input", choices=["rgb", "rgb_geo"], default="rgb",
                   help="CNN input: colour (paper, official partition_hf=[rgb]) or colour + "
                        "local geometric descriptors (a variant)")
    p.add_argument("--max-rooms", type=int, default=0, help="debug: use only the first N train rooms")
    p.add_argument("--extra-split", default=None,
                   help="also train on this labelled split (e.g. val: overfits the visible evaluation)")
    p.add_argument("--log-every", type=int, default=250)
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    names = split_rooms("train")
    if args.max_rooms > 0:
        names = names[: args.max_rooms]
    if args.extra_split:
        names = names + split_rooms(args.extra_split)
    rooms = []
    for n in names:
        r = load_room(n)
        coords = torch.from_numpy(r["coords"]).long().to(dev)
        rgb = torch.from_numpy(r["rgb"]).float().div_(255.0).to(dev)
        with torch.no_grad():
            feats = cnn_input(coords, rgb, args.input)   # computed on the full room
        rooms.append((coords, feats, torch.from_numpy(r["labels"]).long().to(dev)))
    print(f"[train] {len(rooms)} rooms, {sum(c.shape[0] for c, _, _ in rooms)} voxels on {dev}", flush=True)

    in_dim = rooms[0][1].shape[1]
    model = TransitionCNN(in_dim=in_dim, width=args.width, out_dim=32, depth=args.depth).to(dev)
    print(f"[train] parameters: {parameter_count(model)}", flush=True)
    if args.steps == 0:
        torch.save(model.state_dict(), out / "model.pt")
        (out / "config.json").write_text(json.dumps({**vars(args), "parameters": parameter_count(model)}, indent=1))
        return
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    r_vox2 = (args.crop_radius / VOXEL_SIZE) ** 2
    log, t0, run = [], time.time(), []
    model.train()
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.crops_per_step):
            coords, feats, labels = rooms[int(rng.integers(len(rooms)))]
            centre = coords[int(rng.integers(coords.shape[0]))]
            keep = ((coords - centre).float() ** 2).sum(1) <= r_vox2
            c = coords[keep].clone()
            # exact grid symmetries: optional x/y swap and flips
            if rng.random() < 0.5:
                c = c[:, [1, 0, 2]]
            if rng.random() < 0.5:
                c[:, 0] = -c[:, 0]
            if rng.random() < 0.5:
                c[:, 1] = -c[:, 1]
            c = c - c.min(dim=0).values
            nbr = neighbor_table(c, OFFSETS_3x3x3)
            emb = model(feats[keep], nbr)
            u, v = knn_edges(c, k=args.knn, nbr26=nbr[:, 1:])
            loss = transition_loss(emb, labels[keep], u, v, rho_intra=args.rho_intra,
                                   tau=args.tau, gamma=args.gamma)
            if loss is None:
                continue
            (loss / args.crops_per_step).backward()
            run.append(float(loss.detach()))
        opt.step()
        if step + 1 in (1, 10, 50):
            print(f"[train] step {step + 1}: {time.time() - t0:.1f}s elapsed, "
                  f"last crop {int(c.shape[0])} voxels", flush=True)
        if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            m = float(np.mean(run)) if run else float("nan")
            log.append({"step": step + 1, "loss": m, "seconds": round(time.time() - t0, 1)})
            print(f"[train] step {step + 1}/{args.steps} loss {m:.4f} ({time.time() - t0:.0f}s)", flush=True)
            run = []
    torch.save(model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(json.dumps(
        {**vars(args), "parameters": parameter_count(model), "log": log}, indent=1))
    print(f"[train] saved {out / 'model.pt'}", flush=True)


if __name__ == "__main__":
    main()
