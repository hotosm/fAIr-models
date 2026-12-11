"""Box detection metrics on the validation split, scored through the exported ONNX so they describe what is served.

Definitions (single class, boxes in chip pixels):
- a prediction is a true positive when it matches an unmatched label of its chip at IoU >= 0.5, predictions taken in
  descending score (greedy one-to-one matching);
- `precision`, `recall`, `f1` count the predictions with a score strictly above the confidence threshold (the rule the
  served decoder applies), false positives on chips without labels included;
- `map50` is the all-point interpolated average precision over every candidate detection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .inference import decode, preprocess_array, read_chip, run_session

IOU_MATCH = 0.5
Box = tuple[float, float, float, float]


def box_iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_chip(predictions: list[tuple[Box, float]], labels: list[Box], iou: float = IOU_MATCH) -> list[bool]:
    """True-positive flag per prediction (in the given order), each label matched at most once."""
    used: set[int] = set()
    flags: list[bool] = []
    for box, _ in predictions:
        best, best_iou = -1, iou
        for index, label in enumerate(labels):
            if index in used:
                continue
            value = box_iou(box, label)
            if value >= best_iou:
                best, best_iou = index, value
        if best >= 0:
            used.add(best)
        flags.append(best >= 0)
    return flags


def average_precision(scored_flags: list[tuple[float, bool]], n_labels: int) -> float:
    """All-point interpolated AP from `(score, is_true_positive)` pairs."""
    if n_labels == 0 or not scored_flags:
        return 0.0
    ordered = sorted(scored_flags, key=lambda pair: -pair[0])
    tp = np.cumsum([flag for _, flag in ordered], dtype=np.float64)
    fp = np.cumsum([not flag for _, flag in ordered], dtype=np.float64)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_labels
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    previous = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - previous) * precision))


def score_detections(
    predictions: dict[str, list[tuple[Box, float]]],
    labels: dict[str, list[Box]],
    threshold: float,
    iou: float = IOU_MATCH,
) -> dict[str, float]:
    """`precision`, `recall`, `f1` above `threshold` and `map50`, over all chips of `labels`."""
    n_labels = sum(len(boxes) for boxes in labels.values())
    all_flags: list[tuple[float, bool]] = []
    tp = fp = 0
    for name, chip_labels in labels.items():
        ordered = sorted(predictions.get(name, []), key=lambda pair: -pair[1])
        for (_, score), flag in zip(ordered, match_chip(ordered, chip_labels, iou), strict=True):
            all_flags.append((score, flag))
        kept = [pair for pair in ordered if pair[1] > threshold]
        flags = match_chip(kept, chip_labels, iou)
        tp += sum(flags)
        fp += len(flags) - sum(flags)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_labels if n_labels else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": average_precision(all_flags, n_labels),
    }


def session_predictions(
    session: Any, chips_dir: Path, names: list[str], max_detections: int
) -> dict[str, list[tuple[Box, float]]]:
    """Every candidate detection (threshold 0) per chip, boxes in chip pixels."""
    out: dict[str, list[tuple[Box, float]]] = {}
    for name in names:
        rgb, _, _ = read_chip(chips_dir / name)
        height, width = rgb.shape[:2]
        dets, logits = run_session(session, preprocess_array(rgb))
        rows = decode(dets[0], logits[0], 0.0, max_detections)
        out[name] = [
            ((float(r[0] * width), float(r[1] * height), float(r[2] * width), float(r[3] * height)), float(r[4]))
            for r in rows
        ]
    return out


def score_session(
    session: Any,
    chips_dir: Path,
    labels: dict[str, list[Box]],
    names: list[str],
    threshold: float,
    max_detections: int,
) -> dict[str, float]:
    """Metrics of an ONNX session on the chips `names` (labelled or empty) against their pixel-box labels."""
    predictions = session_predictions(session, chips_dir, names, max_detections)
    return score_detections(predictions, {name: labels.get(name, []) for name in names}, threshold)
