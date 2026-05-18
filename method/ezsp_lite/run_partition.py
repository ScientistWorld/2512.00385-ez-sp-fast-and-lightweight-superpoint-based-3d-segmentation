#!/usr/bin/env python3
"""Run a compact EZ-SP partition-quality reproduction.

The implementation preserves the paper's core computation:
1. learn point embeddings with a 3-layer sparse-convolution transition net,
2. build an 8-nearest-neighbor graph,
3. greedily merge graph components using the contour-prior gain from the paper,
4. evaluate the resulting superpoints with oracle majority-label mIoU.

The official code uses TorchSparse.  This compact path keeps the same sparse
active-voxel convolutional computation in pure PyTorch so the smoke/core
experiment does not depend on compiling CUDA extensions.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from data.s3dis_tools.s3dis import iter_room_dirs, load_room, normalize_features


def balanced_room_subset(data_root: Path, areas: list[int], limit: int) -> list[Path]:
    """Pick rooms round-robin across areas instead of taking one area prefix."""
    by_area = [iter_room_dirs(data_root, [area]) for area in areas]
    selected: list[Path] = []
    cursor = 0
    while len(selected) < limit and any(cursor < len(rooms) for rooms in by_area):
        for rooms in by_area:
            if cursor < len(rooms):
                selected.append(rooms[cursor])
                if len(selected) == limit:
                    break
        cursor += 1
    return selected


class SparseSubmanifoldConv(nn.Module):
    """Small active-site 3D sparse convolution.

    The layer computes a 3x3x3 submanifold convolution over occupied voxels:
    output features are produced only at input-active voxel coordinates, and
    neighbor messages are gathered from active voxels in the same coordinate
    set.  It is intentionally simple and CPU/Python-indexed, but the
    computation matches the sparse convolutional transition backbone used by
    EZ-SP more closely than a dense point MLP.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.offsets = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        ]
        self.weights = nn.ModuleList(
            [nn.Linear(in_dim, out_dim, bias=False) for _ in self.offsets]
        )
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, coords: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        coords_cpu = coords.detach().cpu().tolist()
        index = {tuple(c): i for i, c in enumerate(coords_cpu)}
        out = feats.new_zeros((coords.shape[0], self.bias.numel()))

        for offset, linear in zip(self.offsets, self.weights):
            ox, oy, oz = offset
            src_ids, dst_ids = [], []
            for dst, (x, y, z) in enumerate(coords_cpu):
                src = index.get((x + ox, y + oy, z + oz))
                if src is not None:
                    src_ids.append(src)
                    dst_ids.append(dst)
            if not src_ids:
                continue
            src_t = torch.as_tensor(src_ids, dtype=torch.long, device=feats.device)
            dst_t = torch.as_tensor(dst_ids, dtype=torch.long, device=feats.device)
            out.index_add_(0, dst_t, linear(feats[src_t]))

        return out + self.bias


class SparsePointEmbeddingNet(nn.Module):
    """EZ-SP transition embedding backbone with three sparse conv layers."""

    def __init__(
        self,
        in_dim: int = 6,
        width: int = 32,
        out_dim: int = 32,
        voxel_size: float = 0.03,
    ):
        super().__init__()
        self.voxel_size = voxel_size
        self.conv1 = SparseSubmanifoldConv(in_dim, width)
        self.conv2 = SparseSubmanifoldConv(width, width)
        self.conv3 = SparseSubmanifoldConv(width, width)
        self.head = nn.Linear(width, out_dim)

    def forward(self, feats: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        shifted = xyz - xyz.amin(dim=0, keepdim=True)
        point_coords = torch.floor(shifted / self.voxel_size).to(torch.long)
        coords, inverse = torch.unique(point_coords, dim=0, return_inverse=True)

        voxel_feats = feats.new_zeros((coords.shape[0], feats.shape[1]))
        voxel_feats.index_add_(0, inverse, feats)
        counts = torch.bincount(inverse, minlength=coords.shape[0]).to(feats.device)
        voxel_feats = voxel_feats / counts.clamp_min(1).unsqueeze(1)

        x = F.relu(self.conv1(coords, voxel_feats), inplace=True)
        x = F.relu(self.conv2(coords, x), inplace=True)
        x = F.relu(self.conv3(coords, x), inplace=True)
        voxel_emb = self.head(x)
        return voxel_emb[inverse]


def knn_edges(xyz: torch.Tensor, k: int = 8) -> torch.Tensor:
    dist = torch.cdist(xyz, xyz)
    nn_idx = dist.topk(k + 1, largest=False).indices[:, 1:]
    src = torch.arange(xyz.shape[0], device=xyz.device).repeat_interleave(k)
    dst = nn_idx.reshape(-1)
    edges = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
    return torch.unique(edges, dim=1)


def transition_loss(
    emb: torch.Tensor,
    labels: torch.Tensor,
    edges: torch.Tensor,
    rho_intra: float = 0.1,
    tau: float = 1.0,
) -> torch.Tensor:
    src, dst = edges
    same = labels[src] == labels[dst]
    inter_idx = torch.nonzero(~same, as_tuple=False).flatten()
    intra_idx = torch.nonzero(same, as_tuple=False).flatten()
    if inter_idx.numel() == 0 or intra_idx.numel() == 0:
        keep = torch.arange(edges.shape[1], device=edges.device)
    else:
        max_intra = max(1, int((rho_intra / max(1e-6, 1.0 - rho_intra)) * inter_idx.numel()))
        if intra_idx.numel() > max_intra:
            intra_idx = intra_idx[torch.randperm(intra_idx.numel(), device=edges.device)[:max_intra]]
        keep = torch.cat([inter_idx, intra_idx])
    d = torch.linalg.norm(emb[edges[0, keep]] - emb[edges[1, keep]], dim=1)
    affinity = torch.exp(-d / tau).clamp(1e-6, 1 - 1e-6)
    target_same = labels[edges[0, keep]] == labels[edges[1, keep]]
    loss = torch.empty_like(affinity)
    loss[target_same] = -torch.log(affinity[target_same])
    loss[~target_same] = -torch.log(1 - affinity[~target_same])
    return loss.mean()


class DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def relabel(ids: np.ndarray) -> np.ndarray:
    _, inv = np.unique(ids, return_inverse=True)
    return inv.astype(np.int64)


def contour_prior_partition(
    emb: np.ndarray,
    xyz: np.ndarray,
    edges: np.ndarray,
    reg: float = 0.02,
    min_size: int = 5,
    max_iterations: int = 20,
) -> np.ndarray:
    comp = np.arange(emb.shape[0], dtype=np.int64)
    iteration_cap = 1000 if max_iterations <= 0 else max_iterations
    for _ in range(iteration_cap):
        comp = relabel(comp)
        n_comp = int(comp.max()) + 1
        sizes = np.bincount(comp, minlength=n_comp).astype(np.float32)
        sums = np.zeros((n_comp, emb.shape[1]), dtype=np.float32)
        np.add.at(sums, comp, emb)
        means = sums / np.maximum(sizes[:, None], 1)

        boundary = defaultdict(float)
        for a, b in edges.T:
            ca, cb = int(comp[a]), int(comp[b])
            if ca != cb:
                key = (ca, cb) if ca < cb else (cb, ca)
                boundary[key] += 1.0

        best: dict[int, tuple[float, int]] = {}
        for (ca, cb), w in boundary.items():
            diff = means[ca] - means[cb]
            penalty = (sizes[ca] * sizes[cb] / (sizes[ca] + sizes[cb])) * float(diff @ diff)
            gain = -penalty + reg * w
            for src, dst in ((ca, cb), (cb, ca)):
                if sizes[src] < min_size or gain > 0:
                    if src not in best or gain > best[src][0]:
                        best[src] = (gain, dst)

        if not best:
            break

        dsu = DSU(n_comp)
        for src, (_, dst) in best.items():
            dsu.union(src, dst)
        new_comp = np.array([dsu.find(int(c)) for c in comp], dtype=np.int64)
        if np.array_equal(relabel(new_comp), comp):
            break
        comp = relabel(new_comp)

    return relabel(comp)


def oracle_predictions(super_index: np.ndarray, labels: np.ndarray) -> np.ndarray:
    pred = np.empty_like(labels)
    for sid in np.unique(super_index):
        mask = super_index == sid
        majority = np.bincount(labels[mask], minlength=13).argmax()
        pred[mask] = majority
    return pred


def run(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    data_root = Path(args.data_root)
    train_rooms = balanced_room_subset(data_root, [1, 2, 3, 4, 6], args.train_rooms)
    eval_rooms = iter_room_dirs(data_root, [5])[: args.eval_rooms]
    if not train_rooms or not eval_rooms:
        raise SystemExit(f"S3DIS rooms not found under {data_root}/raw")

    model = SparsePointEmbeddingNet(voxel_size=args.voxel_size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    model.train()
    for epoch in range(args.epochs):
        losses = []
        for i, room_dir in enumerate(train_rooms):
            room = load_room(room_dir, max_points=args.train_points, seed=args.seed + epoch * 100 + i)
            feats = torch.from_numpy(normalize_features(room.xyz, room.rgb)).to(device)
            xyz = torch.from_numpy(room.xyz).to(device)
            labels = torch.from_numpy(room.labels).to(device)
            edges = knn_edges(xyz, k=8)
            opt.zero_grad(set_to_none=True)
            emb = model(feats, xyz)
            loss = transition_loss(emb, labels, edges, rho_intra=0.1)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        print(f"epoch={epoch + 1} transition_loss={np.mean(losses):.4f}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_pred, all_target = [], []
    room_stats = []
    model.eval()
    with torch.no_grad():
        for i, room_dir in enumerate(eval_rooms):
            room = load_room(room_dir, max_points=args.eval_points, seed=args.seed + 1000 + i)
            feats = torch.from_numpy(normalize_features(room.xyz, room.rgb)).to(device)
            xyz_t = torch.from_numpy(room.xyz).to(device)
            # The official EZ-SP transform partitions the raw CNN features.
            # L2-normalizing here changes the scale of the contour-prior
            # energy and makes the paper's lambda=0.02 overly aggressive.
            emb = model(feats, xyz_t).cpu().numpy()
            edges = knn_edges(xyz_t, k=8).cpu().numpy()
            super_index = contour_prior_partition(
                emb,
                room.xyz,
                edges,
                reg=args.reg,
                min_size=args.min_size,
                max_iterations=args.max_iterations,
            )
            pred = oracle_predictions(super_index, room.labels)
            all_pred.append(pred)
            all_target.append(room.labels)
            room_stats.append(
                {
                    "room_id": room.room_id,
                    "points": int(room.labels.size),
                    "superpoints": int(super_index.max() + 1),
                }
            )

    pred = np.concatenate(all_pred)
    target = np.concatenate(all_target)
    np.save(out_dir / "pred.npy", pred)
    np.save(out_dir / "target.npy", target)
    with open(out_dir / "partition_stats.json", "w") as f:
        json.dump(
            {
                "method": "ezsp_lite",
                "backbone": "3_layer_submanifold_sparse_conv",
                "seed": args.seed,
                "epochs": args.epochs,
                "learning_rate": args.lr,
                "voxel_size": args.voxel_size,
                "partition_embedding": "raw_cnn_features",
                "regularization": args.reg,
                "min_size": args.min_size,
                "max_iterations": args.max_iterations,
                "train_points_per_room": args.train_points,
                "eval_points_per_room": args.eval_points,
                "parameter_count": int(sum(p.numel() for p in model.parameters())),
                "train_rooms": [str(p) for p in train_rooms],
                "eval_rooms": [str(p) for p in eval_rooms],
                "room_stats": room_stats,
            },
            f,
            indent=2,
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/home/user/data/s3dis")
    p.add_argument("--output-dir", default="/home/user/predictions/ezsp_partition_area5")
    p.add_argument("--train-rooms", type=int, default=8)
    p.add_argument("--eval-rooms", type=int, default=3)
    p.add_argument("--train-points", type=int, default=2048)
    p.add_argument("--eval-points", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--voxel-size", type=float, default=0.03)
    p.add_argument("--reg", type=float, default=0.02)
    p.add_argument("--min-size", type=int, default=5)
    p.add_argument("--max-iterations", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())
