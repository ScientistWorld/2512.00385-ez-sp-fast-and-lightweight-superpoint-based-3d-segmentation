#!/usr/bin/env python3
"""Visible train-slice evaluator for segmentation prediction artifacts.

This evaluator is method-agnostic: it reads predictions already written by a
method and scores a deterministic, label-stratified half of those outputs. It
does not import from method/ or from eval/test/.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


SLICE_NAME = "train"
SLICE_SEED = 251200385
SLICE_FRACTION = 0.5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("evaluate_train")


DATASET_INFO = {
    "S3DIS": {
        "num_classes": 13,
        "class_names": [
            "ceiling", "floor", "wall", "beam", "column", "window",
            "door", "chair", "table", "bookcase", "sofa", "board", "clutter",
        ],
    },
    "DALES": {
        "num_classes": 8,
        "class_names": [
            "Ground", "Vegetation", "Cars", "Trucks",
            "Power lines", "Fences", "Poles", "Buildings",
        ],
    },
    "KITTI-360": {
        "num_classes": 15,
        "class_names": [
            "road", "sidewalk", "building", "wall", "fence", "pole",
            "traffic_light", "traffic_sign", "vegetation", "terrain",
            "person", "car", "truck", "motorcycle", "bicycle",
        ],
    },
}


class ConfusionMatrix:
    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.confmat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        pred = np.asarray(pred, dtype=np.int64).ravel()
        target = np.asarray(target, dtype=np.int64).ravel()
        if pred.shape != target.shape:
            raise ValueError(f"Prediction/target shape mismatch: {pred.shape} vs {target.shape}")

        valid = (target >= 0) & (target < self.num_classes)
        pred = np.clip(pred[valid], 0, self.num_classes - 1)
        target = target[valid]
        idx = self.num_classes * target + pred
        counts = np.bincount(idx, minlength=self.num_classes * self.num_classes)
        self.confmat += counts.reshape(self.num_classes, self.num_classes)

    def iou(self) -> Tuple[np.ndarray, np.ndarray]:
        gt_count = self.confmat.sum(axis=1).astype(np.float64)
        pred_count = self.confmat.sum(axis=0).astype(np.float64)
        tp = self.confmat.diagonal().astype(np.float64)
        union = gt_count + pred_count - tp
        seen = union > 1e-3
        out = np.zeros(self.num_classes, dtype=np.float64)
        out[seen] = (tp[seen] / (union[seen] + 1e-8)) * 100.0
        return out, seen

    def miou(self) -> float:
        iou, seen = self.iou()
        return float(iou[seen].mean()) if seen.any() else 0.0

    def oa(self) -> float:
        return float(self.confmat.diagonal().sum() / max(self.confmat.sum(), 1)) * 100.0

    def macc(self) -> float:
        gt_count = self.confmat.sum(axis=1).astype(np.float64)
        tp = self.confmat.diagonal().astype(np.float64)
        seen = gt_count > 0
        return float((tp[seen] / gt_count[seen]).mean()) * 100.0 if seen.any() else 0.0


def load_predictions_hdf5(path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    import h5py

    pred_by_level: Dict[int, List[np.ndarray]] = {}
    target_by_level: Dict[int, List[np.ndarray]] = {}
    with h5py.File(path, "r") as f:
        def visit_items(name: str, obj: Any) -> None:
            if not isinstance(obj, h5py.Dataset):
                return
            level = 0
            for token in name.replace("[", "/").replace("]", "/").split("/"):
                if token.isdigit():
                    level = max(level, int(token))
            if "semantic_pred" in name:
                pred_by_level.setdefault(level, []).append(np.array(obj))
            elif name.endswith("/y") or name.endswith("/y_csr"):
                target_by_level.setdefault(level, []).append(np.array(obj))

        f.visititems(visit_items)

    if not pred_by_level:
        raise ValueError(f"No semantic_pred datasets found in {path}")
    for level in sorted(pred_by_level, reverse=True):
        preds = np.concatenate(pred_by_level[level])
        targets = np.concatenate(target_by_level.get(level, [])) if level in target_by_level else None
        if targets is None or preds.shape[0] == targets.shape[0]:
            return preds, targets
    level = max(pred_by_level)
    return np.concatenate(pred_by_level[level]), None


def load_predictions_directory(pred_dir: str, split: str) -> Tuple[np.ndarray, np.ndarray]:
    pred_path = Path(pred_dir)

    nested_h5 = pred_path / "predictions" / split
    if nested_h5.exists():
        all_preds, all_targets = [], []
        for h5_path in sorted(nested_h5.glob("batch_*.h5")):
            preds, targets = load_predictions_hdf5(h5_path)
            all_preds.append(preds)
            if targets is not None:
                all_targets.append(targets)
        if all_preds and all_targets:
            return np.concatenate(all_preds), np.concatenate(all_targets)

    pred_npy = pred_path / "pred.npy"
    target_npy = pred_path / "target.npy"
    if pred_npy.exists() and target_npy.exists():
        return np.load(pred_npy), np.load(target_npy)

    all_preds, all_targets = [], []
    for npy_path in sorted(pred_path.glob("*.npy")):
        data = np.load(npy_path, allow_pickle=True).item()
        all_preds.append(data["pred"])
        all_targets.append(data["target"])
    if all_preds:
        return np.concatenate(all_preds), np.concatenate(all_targets)

    raise FileNotFoundError(f"No supported prediction files found in {pred_dir}")


def stratified_slice_mask(targets: np.ndarray, num_classes: int) -> np.ndarray:
    targets = np.asarray(targets, dtype=np.int64).ravel()
    selected = np.zeros(targets.shape[0], dtype=bool)
    rng = np.random.default_rng(SLICE_SEED)

    for class_id in range(num_classes):
        indices = np.flatnonzero(targets == class_id)
        if indices.size == 0:
            continue
        shuffled = indices.copy()
        rng.shuffle(shuffled)
        cutoff = int(np.ceil(shuffled.size * SLICE_FRACTION))
        selected[shuffled[:cutoff]] = True

    return selected


def compute_metrics(preds: np.ndarray, targets: np.ndarray, dataset: str, class_names: Optional[List[str]]) -> Dict[str, float]:
    info = DATASET_INFO.get(dataset, {})
    num_classes = len(class_names) if class_names else int(info.get("num_classes", 13))
    mask = stratified_slice_mask(targets, num_classes)
    if not mask.any():
        raise ValueError("The train slice selected zero examples")

    cm = ConfusionMatrix(num_classes)
    cm.update(preds[mask], targets[mask])
    metrics: Dict[str, float] = {
        "mIoU": round(cm.miou(), 2),
        "OA": round(cm.oa(), 2),
        "mAcc": round(cm.macc(), 2),
        "slice_points": int(mask.sum()),
        "total_points": int(mask.size),
    }
    return metrics


def load_reference(path: Path) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def load_existing_scores(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"experiments": {}}
    with open(path) as f:
        data = json.load(f)
    return data if isinstance(data.get("experiments"), dict) else {"experiments": {}}


def filter_reference_metrics(metrics: Dict[str, Any], reference: Dict[str, Any], experiment: str) -> Dict[str, float]:
    declared = reference.get("experiments", {}).get(experiment, {}).get("metrics", {})
    if not declared:
        return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
    return {
        k: v for k, v in metrics.items()
        if k in declared and isinstance(v, (int, float)) and v is not None
    }


def infer_experiment(pred_dir: str, dataset: str, s3dis_fold: Optional[int]) -> str:
    lower = pred_dir.lower()
    if dataset == "S3DIS":
        if "partition" in lower:
            return "s3dis_partition_area5"
        if "area5" in lower or s3dis_fold == 5:
            return "s3dis_area5"
        return "s3dis_segmentation"
    if dataset == "DALES":
        return "dales_segmentation"
    if dataset in {"KITTI-360", "KITTI360"}:
        return "kitti360_segmentation"
    return "s3dis_segmentation"


def infer_param_count(pred_dir: str, explicit: Optional[float]) -> Optional[float]:
    if explicit is not None:
        return explicit
    stats_path = Path(pred_dir) / "partition_stats.json"
    if not stats_path.exists():
        return None
    with open(stats_path) as f:
        stats = json.load(f)
    if "parameter_count" in stats:
        return round(float(stats["parameter_count"]) / 1_000_000.0, 4)
    if stats.get("method") == "grid_partition":
        return 0.0
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score the visible train slice of prediction artifacts.")
    parser.add_argument("--pred-dir", "-p", required=True)
    parser.add_argument("--experiment", "-e", default=None)
    parser.add_argument("--dataset", "-d", choices=["S3DIS", "DALES", "KITTI-360"], default="S3DIS")
    parser.add_argument("--split", default="test")
    parser.add_argument("--target-dir", "-t", default=None)
    parser.add_argument("--reference", "-r", default="/home/user/scoring/reference.json")
    parser.add_argument("--output", "-o", default="/home/user/scoring/scores_train.json")
    parser.add_argument("--method", "-m", required=True)
    parser.add_argument("--class-names", nargs="+", default=None)
    parser.add_argument("--s3dis-fold", type=int, default=None, dest="s3dis_fold")
    parser.add_argument("--param-count-M", type=float, default=None, dest="param_count_M")
    parser.add_argument("--throughput-Mpts", type=float, default=None, dest="throughput_Mpts")
    parser.add_argument("--inference-time-s", type=float, default=None, dest="inference_time_s")
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    args = build_parser().parse_args(argv)
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    reference = load_reference(Path(args.reference))
    experiment = args.experiment or infer_experiment(args.pred_dir, args.dataset, args.s3dis_fold)
    preds, targets = load_predictions_directory(args.pred_dir, args.split)
    if args.target_dir:
        target_path = Path(args.target_dir)
        if target_path.is_file():
            targets = np.load(target_path)
        else:
            _, targets = load_predictions_directory(args.target_dir, args.split)
    if targets is None:
        raise ValueError("Ground-truth targets are required for scoring")

    class_names = args.class_names or DATASET_INFO.get(args.dataset, {}).get("class_names")
    metrics = compute_metrics(preds, targets, args.dataset, class_names)
    param_count = infer_param_count(args.pred_dir, args.param_count_M)
    if param_count is not None:
        metrics["param_count_M"] = param_count
    if args.throughput_Mpts is not None:
        metrics["throughput_Mpts"] = round(float(args.throughput_Mpts), 4)
    if args.inference_time_s is not None:
        metrics["inference_time_s"] = round(float(args.inference_time_s), 4)

    score_metrics = filter_reference_metrics(metrics, reference, experiment)
    if not score_metrics:
        log.error("No metrics for %s matched reference.json", experiment)
        sys.exit(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = load_existing_scores(output_path)
    output.setdefault("experiments", {})
    output["experiments"].setdefault(experiment, {"results": {}})
    output["experiments"][experiment]["slice"] = SLICE_NAME
    output["experiments"][experiment].setdefault("results", {})
    output["experiments"][experiment]["results"][args.method] = score_metrics
    prediction_dirs = output.get("_metadata", {}).get("prediction_dirs", {})
    prediction_dirs[args.method] = args.pred_dir
    output["_metadata"] = {
        "slice": SLICE_NAME,
        "last_method": args.method,
        "last_experiment": experiment,
        "last_args": vars(args),
        "prediction_dirs": prediction_dirs,
        "split_seed": SLICE_SEED,
        "split_fraction": SLICE_FRACTION,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    log.info("Wrote %s scores for %s to %s", SLICE_NAME, args.method, output_path)
    return output


if __name__ == "__main__":
    main()
