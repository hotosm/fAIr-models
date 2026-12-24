"""Pixel and object metrics, independent of the training runtime."""

from typing import Any

import numpy as np


def confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int = 6, ignore: int = 255) -> np.ndarray:
    """Count target rows against predicted columns, excluding ignored pixels."""
    pred, target = np.asarray(pred), np.asarray(target)
    if pred.shape != target.shape:
        raise ValueError("Prediction and target shapes differ")
    keep = target != ignore
    p, t = pred[keep], target[keep]
    if any(not np.issubdtype(a.dtype, np.integer) for a in (p, t)):
        raise ValueError("Class ids must be integers")
    if num_classes < 1 or np.any((p < 0) | (p >= num_classes) | (t < 0) | (t >= num_classes)):
        raise ValueError("Class id outside the declared class range")
    return np.bincount(t.astype(np.int64) * num_classes + p, minlength=num_classes**2).reshape(num_classes, num_classes)


def per_class_iou(cm: np.ndarray) -> tuple[dict[int, float | None], list[int]]:
    """Return class IoU and classes absent from both target and prediction."""
    cm = np.asarray(cm)
    union = cm.sum(0) + cm.sum(1) - cm.diagonal()
    absent = np.flatnonzero(union == 0).tolist()
    return {i: float(cm[i, i] / n) if n else None for i, n in enumerate(union)}, absent


def mean_iou_present(cm: np.ndarray) -> float | None:
    """Average IoU of roof classes with target pixels."""
    iou, _ = per_class_iou(cm)
    values = [v for i in range(1, min(6, len(cm))) if (v := iou[i]) is not None and cm[i].sum() > 0]
    return float(np.mean(values)) if values else None


def precision_recall_f1(true: int, predicted: int, reference: int) -> tuple[float, float, float]:
    """Scores from counts; zero when a denominator is empty."""
    precision = true / predicted if predicted else 0.0
    recall = true / reference if reference else 0.0
    total = precision + recall
    return precision, recall, 2 * precision * recall / total if total else 0.0


def match_objects(predicted: list[tuple[int, Any]], reference: list[tuple[int, Any]], threshold: float = 0.5) -> int:
    """Count one-to-one (class, polygon) matches of the same class with IoU above the threshold."""
    unused = list(reference)
    matches = 0
    for class_id, geometry in predicted:
        for index, (other_class, other) in enumerate(unused):
            if class_id != other_class:
                continue
            overlap = geometry.intersection(other).area
            if overlap and overlap / (geometry.area + other.area - overlap) > threshold:
                matches += 1
                del unused[index]
                break
    return matches
