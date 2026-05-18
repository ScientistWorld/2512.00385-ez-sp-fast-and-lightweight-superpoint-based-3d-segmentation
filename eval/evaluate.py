#!/usr/bin/env python3
"""
General-purpose evaluation code for 3D semantic segmentation.

Supports any method that outputs point-wise or superpoint-wise semantic
predictions in the expected format. This module is deliberately standalone:
it must not import from method/, so future methods can be evaluated unchanged.

Expected prediction file format (HDF5 or numpy):
    predictions:  int64 array  of shape (N,)  — semantic labels per point/superpoint
    targets:      int64 array  of shape (N,)  — ground truth labels per point/superpoint
or (legacy superpoint_transformer format):
    The superpoint_transformer saves predictions as HDF5 files with:
        semantic_pred at level 0 (points) and level 1 (superpoints)
        y (ground truth) stored in the Data object

Output: scoring/scores.json — nested by experiment and method, matching
scoring/reference.json:
    {"experiments": {"s3dis_area5": {"results": {"ezsp": {"mIoU": 69.6}}}}}
"""

import os
import sys
import json
import argparse
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("evaluate")


# --------------------------------------------------------------------------- #
# Standalone ConfusionMatrix
# --------------------------------------------------------------------------- #

class ConfusionMatrix:
    """Standalone ConfusionMatrix for mIoU computation.

    Works entirely with numpy arrays, and does not depend on the reproduced
    method implementation.
    """

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.confmat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, target: np.ndarray):
        """Accumulate predictions and targets into the confusion matrix.

        Args:
            pred: int array of shape (N,) with predicted class labels
            target: int array of shape (N,) with ground truth labels
        """
        pred = np.asarray(pred, dtype=np.int64).ravel()
        target = np.asarray(target, dtype=np.int64).ravel()
        assert pred.shape == target.shape

        valid = (target >= 0) & (target < self.num_classes)
        pred = pred[valid]
        target = target[valid]
        pred = np.clip(pred, 0, self.num_classes - 1)

        idx = self.num_classes * target + pred
        counts = np.bincount(idx, minlength=self.num_classes * self.num_classes)
        self.confmat += counts.reshape(self.num_classes, self.num_classes)

    def iou(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute per-class IoU on a 0-100 scale."""
        gt_count = self.confmat.sum(axis=1).astype(np.float64)
        pred_count = self.confmat.sum(axis=0).astype(np.float64)
        tp = self.confmat.diagonal().astype(np.float64)
        union = gt_count + pred_count - tp
        iou = np.zeros(self.num_classes, dtype=np.float64)
        seen = union > 1e-3
        iou[seen] = (tp[seen] / (union[seen] + 1e-8)) * 100.0
        return iou, seen

    def miou(self) -> float:
        """Compute mean IoU over all seen classes."""
        iou, seen = self.iou()
        if not seen.any():
            return 0.0
        return float(iou[seen].mean())

    def oa(self) -> float:
        """Overall accuracy on a 0-100 scale."""
        return float(self.confmat.diagonal().sum() / max(self.confmat.sum(), 1)) * 100.0

    def macc(self) -> float:
        """Mean per-class accuracy on a 0-100 scale."""
        gt_count = self.confmat.sum(axis=1).astype(np.float64)
        tp = self.confmat.diagonal().astype(np.float64)
        seen = gt_count > 0
        if not seen.any():
            return 0.0
        return float((tp[seen] / gt_count[seen]).mean()) * 100.0


# --------------------------------------------------------------------------- #
# Dataset metadata
# --------------------------------------------------------------------------- #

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


# --------------------------------------------------------------------------- #
# Prediction loading utilities
# --------------------------------------------------------------------------- #

def load_predictions_hdf5(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load predictions and targets from an HDF5 file saved by the
    superpoint_transformer (track_batch / track_test_idx=-1).

    The superpoint_transformer saves HDF5 files where each level contains
    semantic predictions and ground truth. We use level-1 (superpoint-level)
    predictions when available, falling back to level-0 (point-level).
    """
    import h5py

    pred_by_level = {}
    target_by_level = {}

    with h5py.File(path, "r") as f:
        # Navigate into the Data object structure
        def visit_items(name, obj):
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
        raise ValueError(f"No 'semantic_pred' datasets found in {path}")

    # Prefer the highest level for which prediction and target lengths match.
    for level in sorted(pred_by_level, reverse=True):
        preds = np.concatenate(pred_by_level[level])
        targets = np.concatenate(target_by_level.get(level, [])) if level in target_by_level else None
        if targets is None or preds.shape[0] == targets.shape[0]:
            return preds, targets

    level = max(pred_by_level)
    preds = np.concatenate(pred_by_level[level])
    targets = np.concatenate(target_by_level.get(level, [])) if level in target_by_level else None
    return preds, targets


def load_predictions_numpy(pred_path: str, target_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load predictions and targets from numpy .npy files."""
    preds = np.load(pred_path)
    targets = np.load(target_path)
    return preds, targets


def load_predictions_directory(
    pred_dir: str,
    dataset_name: str,
    split: str = "test",
) -> Tuple[np.ndarray, np.ndarray]:
    """Scan a directory for prediction files (HDF5 or numpy) and
    concatenate them into a single array.

    Expected directory layout for superpoint_transformer output:
        pred_dir/
            predictions/
                test/
                    batch_*.h5

    Or for generic output:
        pred_dir/
            *.npy   (each file: dict with 'pred' and 'target' keys)
        pred_dir/
            pred.npy  target.npy
    """
    pred_dir = Path(pred_dir)

    # superpoint_transformer format: predictions/test/batch_*.h5
    spt_pattern = pred_dir / "predictions" / split
    if spt_pattern.exists():
        h5_files = sorted(spt_pattern.glob("batch_*.h5"))
        if h5_files:
            log.info(f"Loading {len(h5_files)} superpoint_transformer HDF5 files from {spt_pattern}")
            all_preds, all_targets = [], []
            for fpath in h5_files:
                try:
                    preds, targets = load_predictions_hdf5(str(fpath))
                    all_preds.append(preds)
                    if targets is not None:
                        all_targets.append(targets)
                except Exception as e:
                    log.warning(f"Failed to load {fpath}: {e}")
            if not all_preds:
                raise ValueError(f"No valid prediction files found in {spt_pattern}")
            preds = np.concatenate(all_preds)
            targets = np.concatenate(all_targets) if all_targets else None
            return preds, targets

    # Generic numpy format: pred.npy / target.npy
    pred_npy = pred_dir / "pred.npy"
    target_npy = pred_dir / "target.npy"
    if pred_npy.exists() and target_npy.exists():
        log.info(f"Loading numpy predictions from {pred_dir}")
        return load_predictions_numpy(str(pred_npy), str(target_npy))

    # Generic format: individual .npy files each containing a dict
    npy_files = sorted(pred_dir.glob("*.npy"))
    if npy_files:
        log.info(f"Loading {len(npy_files)} numpy files as individual predictions")
        all_preds, all_targets = [], []
        for fpath in npy_files:
            try:
                data = np.load(str(fpath), allow_pickle=True).item()
                all_preds.append(data["pred"])
                if "target" in data:
                    all_targets.append(data["target"])
            except Exception as e:
                log.warning(f"Failed to load {fpath}: {e}")
        if not all_preds:
            raise ValueError(f"No valid numpy files found in {pred_dir}")
        preds = np.concatenate(all_preds)
        targets = np.concatenate(all_targets) if all_targets else None
        return preds, targets

    raise FileNotFoundError(
        f"No prediction files found in {pred_dir}. "
        "Expected either superpoint_transformer HDF5 files "
        "(predictions/test/batch_*.h5) or numpy files (pred.npy, target.npy)."
    )


# --------------------------------------------------------------------------- #
# Metrics computation
# --------------------------------------------------------------------------- #

def compute_miou(
    preds: np.ndarray,
    targets: Optional[np.ndarray],
    num_classes: int,
) -> Dict[str, float]:
    """Compute semantic segmentation metrics (mIoU, OA, mAcc) using ConfusionMatrix.

    Args:
        preds:     int array of shape (N,) with predicted class labels
        targets:   int array of shape (N,) with ground truth labels, or None
                   if ground truth is not available (e.g., held-out test set)
        num_classes: number of semantic classes in the dataset

    Returns:
        Dict with keys: mIoU, OA, mAcc, and per-class IoU (iou_class_{name})
    """
    cm = ConfusionMatrix(num_classes)

    if targets is not None:
        cm.update(preds, targets)
    else:
        raise ValueError(
            "Ground truth targets are required for evaluation. "
            "Cannot compute mIoU without targets."
        )

    results = {
        "mIoU": round(cm.miou(), 2),
        "OA": round(cm.oa(), 2),
        "mAcc": round(cm.macc(), 2),
    }

    # Per-class IoU
    iou_vals, seen_mask = cm.iou()
    class_names = DATASET_INFO.get(
        "S3DIS" if num_classes == 13 else "DALES" if num_classes == 8 else "KITTI-360",
        {"class_names": [f"class_{i}" for i in range(num_classes)]},
    )["class_names"]

    for i, (iou, seen) in enumerate(zip(iou_vals, seen_mask)):
        name = class_names[i] if i < len(class_names) else f"class_{i}"
        results[f"iou_{name}"] = round(float(iou), 2) if seen else None

    return results


def evaluate_predictions(
    preds: np.ndarray,
    targets: np.ndarray,
    dataset: str,
    experiment: str,
    class_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """High-level wrapper: compute metrics for a single experiment."""
    info = DATASET_INFO.get(dataset, {})
    num_classes = len(class_names) if class_names else (info.get("num_classes") or 13)

    log.info(
        f"Evaluating {experiment} on {dataset} (num_classes={num_classes}): "
        f"{preds.size:,} predictions"
    )

    return compute_miou(preds, targets, num_classes)


# --------------------------------------------------------------------------- #
# Reference scoring
# --------------------------------------------------------------------------- #

def load_reference(ref_path: str = "/home/user/scoring/reference.json") -> Dict:
    """Load the reference benchmark from reference.json."""
    with open(ref_path) as f:
        return json.load(f)


def score_experiment(
    scores: Dict[str, Dict[str, float]],
    reference: Dict,
) -> Dict[str, Any]:
    """Compare computed scores against reference benchmarks.

    Returns per-experiment scores with a 'pass' flag and details.
    """
    experiments = reference.get("experiments", {})
    proposed_method = reference.get("_metadata", {}).get("proposed_method", "ezsp")
    total_weight = 0.0
    weighted_score = 0.0
    details = {}

    for exp_name, exp_config in experiments.items():
        weight = exp_config.get("weight", 0.0)
        metrics = exp_config.get("metrics", {})
        results = exp_config.get("results", {})
        primary_metric = exp_config.get("primary_metric", "mIoU")

        total_weight += weight

        # Compute the proposed method's score
        exp_scores = scores.get(exp_name, {})
        proposed_score = exp_scores.get(proposed_method, {})
        if not proposed_score:
            details[exp_name] = {
                "status": "MISSING",
                "message": f"No scores found for method '{proposed_method}' in experiment '{exp_name}'",
            }
            continue

        # Score the primary metric vs each baseline
        primary_val = proposed_score.get(primary_metric)
        if primary_val is None:
            details[exp_name] = {
                "status": "MISSING",
                "message": f"Primary metric '{primary_metric}' not found in scores",
            }
            continue

        baseline_scores = {}
        for method, result in results.items():
            if result.get("type") == "baseline":
                baseline_val = result.get(primary_metric)
                if baseline_val is not None:
                    baseline_scores[method] = baseline_val

        # Compare against the best baseline
        best_baseline = max(baseline_scores.values()) if baseline_scores else None
        beat_best = (best_baseline is not None and primary_val >= best_baseline - 0.5)
        close_to_best = (
            best_baseline is not None
            and primary_val >= best_baseline - 2.0
        )

        # Apply metric coefficients
        score_contribution = 0.0
        for metric_name, metric_cfg in metrics.items():
            val = proposed_score.get(metric_name)
            if val is None:
                continue
            coeff = metric_cfg.get("coefficient", 0.0)
            hib = metric_cfg.get("higher_is_better", True)

            # Normalize: 0-100 range for mIoU, 0-100 for OA, etc.
            if hib:
                score_contribution += coeff * min(val / 100.0, 1.0)
            else:
                # Lower-is-better metrics (param count): positive contribution
                # only if we meet the constraint
                constraint = metric_cfg.get("constraint")
                if constraint and val <= constraint:
                    score_contribution += abs(coeff)
                elif constraint:
                    score_contribution += max(0, abs(coeff) * (1 - (val - constraint) / constraint))

        weighted_score += score_contribution * weight

        status = "PASS" if beat_best else ("CLOSE" if close_to_best else "BELOW_BASELINE")
        details[exp_name] = {
            "status": status,
            "weight": weight,
            "primary_metric": primary_metric,
            "proposed_value": primary_val,
            "best_baseline_value": best_baseline,
            "beat_best": beat_best,
            "scores": proposed_score,
        }

    overall_score = weighted_score / max(total_weight, 1e-6)

    return {
        "overall_score": round(overall_score, 4),
        "total_weight": round(total_weight, 4),
        "experiments": details,
    }


def load_existing_scores(path: Path) -> Dict[str, Any]:
    """Load an existing scores.json, normalizing old/flat files if needed."""
    if not path.exists():
        return {"experiments": {}}

    with open(path) as f:
        data = json.load(f)

    if "experiments" in data and isinstance(data["experiments"], dict):
        return data

    # Accept the previous flat format and convert it on write. Ignore metadata
    # keys because automated scoring expects experiment keys only.
    experiments = {}
    for exp_name, exp_data in data.items():
        if exp_name.startswith("_") or not isinstance(exp_data, dict):
            continue
        if "results" in exp_data and isinstance(exp_data["results"], dict):
            experiments[exp_name] = exp_data
        else:
            experiments[exp_name] = {"results": exp_data}
    return {"experiments": experiments}


def flatten_score_experiments(scores: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Normalize nested scores.json to the structure used by score_experiment."""
    raw = scores.get("experiments", scores)
    out = {}
    for exp_name, exp_data in raw.items():
        if exp_name.startswith("_") or not isinstance(exp_data, dict):
            continue
        if "results" in exp_data and isinstance(exp_data["results"], dict):
            out[exp_name] = exp_data["results"]
        else:
            out[exp_name] = exp_data
    return out


def filter_reference_metrics(
    metrics: Dict[str, float],
    reference: Dict[str, Any],
    experiment: str,
) -> Dict[str, float]:
    """Keep only metrics declared for this experiment in reference.json."""
    declared = (
        reference.get("experiments", {})
        .get(experiment, {})
        .get("metrics", {})
    )
    if not declared:
        return {
            k: v for k, v in metrics.items()
            if isinstance(v, (int, float)) and v is not None
        }
    return {
        k: v for k, v in metrics.items()
        if k in declared and isinstance(v, (int, float)) and v is not None
    }


# --------------------------------------------------------------------------- #
# Main evaluation pipeline
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate 3D semantic segmentation predictions against reference benchmarks."
    )
    parser.add_argument(
        "--pred-dir", "-p",
        type=str, default="predictions/ezsp",
        help="Directory containing prediction files (HDF5 or numpy)",
    )
    parser.add_argument(
        "--experiment", "-e",
        type=str, default=None,
        help=(
            "Experiment name (e.g., 's3dis_segmentation'). "
            "If not provided, infers from pred-dir path or dataset flags."
        ),
    )
    parser.add_argument(
        "--dataset", "-d",
        type=str, choices=["S3DIS", "DALES", "KITTI-360"],
        default="S3DIS",
        help="Dataset name for determining num_classes",
    )
    parser.add_argument(
        "--split",
        type=str, default="test",
        help="Dataset split being evaluated (train/val/test)",
    )
    parser.add_argument(
        "--target-dir", "-t",
        type=str, default=None,
        help=(
            "Directory or file containing ground truth targets. "
            "If not provided, targets are loaded from the same source as predictions "
            "(superpoint_transformer HDF5 files contain both)."
        ),
    )
    parser.add_argument(
        "--reference", "-r",
        type=str, default="/home/user/scoring/reference.json",
        help="Path to reference.json benchmark file",
    )
    parser.add_argument(
        "--output", "-o",
        type=str, default="/home/user/scoring/scores.json",
        help="Path to write scores.json output",
    )
    parser.add_argument(
        "--method", "-m",
        type=str, default="ezsp",
        help="Method name used in scoring output (default: ezsp)",
    )
    parser.add_argument(
        "--class-names",
        type=str, nargs="+", default=None,
        help="Override class names (num_classes inferred from length)",
    )
    parser.add_argument(
        "--s3dis-fold",
        type=int, default=None,
        dest="s3dis_fold",
        help="S3DIS fold number (1-6). Used to select the correct experiment key.",
    )
    parser.add_argument(
        "--param-count-M",
        type=float,
        default=None,
        dest="param_count_M",
        help=(
            "Optional model parameter count in millions. Pass this when the "
            "experiment includes a parameter-count constraint."
        ),
    )
    parser.add_argument(
        "--throughput-Mpts",
        type=float,
        default=None,
        dest="throughput_Mpts",
        help=(
            "Optional throughput in million points. Only include when measured "
            "under the same protocol as the submitted artifact."
        ),
    )
    parser.add_argument(
        "--inference-time-s",
        type=float,
        default=None,
        dest="inference_time_s",
        help=(
            "Optional end-to-end inference time in GPU-seconds. Only include "
            "when measured under the same protocol as the submitted artifact."
        ),
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    return parser


def infer_experiment(
    pred_dir: str,
    dataset: str,
    s3dis_fold: Optional[int],
) -> str:
    """Infer the experiment name from prediction directory and dataset."""
    # If it's S3DIS and we know the fold, use the appropriate experiment
    if dataset == "S3DIS":
        pred_dir_lower = pred_dir.lower()
        if "area5" in pred_dir_lower or (s3dis_fold == 5):
            return "s3dis_area5"
        elif s3dis_fold is not None:
            return f"s3dis_segmentation"
        elif "6fold" in pred_dir_lower or "6-fold" in pred_dir_lower:
            return "s3dis_segmentation"
        return "s3dis_segmentation"  # default

    mapping = {
        "S3DIS": "s3dis_segmentation",
        "DALES": "dales_segmentation",
        "KITTI-360": "kitti360_segmentation",
    }
    return mapping.get(dataset, "s3dis_segmentation")


def main(argv: List[str] = None) -> Dict:
    args = build_parser().parse_args(argv)

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    ref_path = Path(args.reference)
    if not ref_path.exists():
        log.error(f"Reference file not found: {ref_path}")
        sys.exit(1)

    reference = load_reference(str(ref_path))

    # Determine experiment name
    experiment = args.experiment
    if experiment is None:
        experiment = infer_experiment(args.pred_dir, args.dataset, args.s3dis_fold)

    log.info(f"Evaluating experiment: {experiment}")
    log.info(f"Dataset: {args.dataset}, Split: {args.split}")
    log.info(f"Prediction directory: {args.pred_dir}")

    # Load predictions and targets
    try:
        preds, targets = load_predictions_directory(
            args.pred_dir,
            dataset_name=args.dataset,
            split=args.split,
        )
    except FileNotFoundError as e:
        log.error(f"Failed to load predictions: {e}")
        sys.exit(1)

    # Load targets separately if target_dir is specified
    if args.target_dir and Path(args.target_dir).exists():
        log.info(f"Loading separate targets from {args.target_dir}")
        target_path = Path(args.target_dir)
        if target_path.is_file():
            targets = np.load(str(target_path))
        else:
            _, targets = load_predictions_directory(
                str(target_path),
                dataset_name=args.dataset,
                split=args.split,
            )

    # Compute metrics
    class_names = args.class_names
    if class_names is None:
        info = DATASET_INFO.get(args.dataset, {})
        class_names = info.get("class_names")

    metrics = evaluate_predictions(
        preds,
        targets,
        dataset=args.dataset,
        experiment=experiment,
        class_names=class_names,
    )

    if args.param_count_M is not None:
        metrics["param_count_M"] = round(float(args.param_count_M), 4)
    if args.throughput_Mpts is not None:
        metrics["throughput_Mpts"] = round(float(args.throughput_Mpts), 4)
    if args.inference_time_s is not None:
        metrics["inference_time_s"] = round(float(args.inference_time_s), 4)

    log.info(f"Computed metrics: {metrics}")

    score_metrics = filter_reference_metrics(metrics, reference, experiment)
    if not score_metrics:
        log.error(
            "No computed metrics match reference.json for experiment '%s'. "
            "Computed keys: %s",
            experiment,
            sorted(metrics),
        )
        sys.exit(1)

    # Write/merge scores.json in the documented nested contract.
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = load_existing_scores(output_path)
    output.setdefault("experiments", {})
    output["experiments"].setdefault(experiment, {"results": {}})
    output["experiments"][experiment].setdefault("results", {})
    output["experiments"][experiment]["results"][args.method] = score_metrics

    method_scores = flatten_score_experiments(output)
    scoring_result = score_experiment(method_scores, reference)
    output["_metadata"] = {
        "last_method": args.method,
        "last_experiment": experiment,
        "last_args": vars(args),
        "scoring": scoring_result,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    log.info(f"Wrote scores to {output_path}")
    log.info(f"Overall score: {scoring_result['overall_score']}")
    log.info(f"Experiment status: {scoring_result['experiments'].get(experiment, {}).get('status', 'UNKNOWN')}")

    return output


if __name__ == "__main__":
    main()
