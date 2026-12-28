"""Scores of the mosquito breeding site model on the validation images."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import shapely

from .predict import CLASS_NAMES

# Share of a box that must be covered to count as a match. A lower value is more lenient and raises all scores.
MIN_COVER = 0.3


def covered(boxes: Any, others: Any) -> Any:
    """Share of each box that the others cover together."""
    return shapely.area(shapely.intersection(boxes, shapely.union_all(others))) / shapely.area(boxes)


def match_groups(predicted: np.ndarray, labeled: np.ndarray) -> list[int]:
    """Count correct predictions, predictions, found labels and labels. A pile may be one box or many."""
    predicted, labeled = shapely.box(*predicted.T), shapely.box(*labeled.T)
    correct = covered(predicted, labeled) >= MIN_COVER
    found = covered(labeled, predicted[correct]) >= MIN_COVER
    return [correct.sum(), len(predicted), found.sum(), len(labeled)]


def predict_split(model: Any, split_dir: Path) -> list[tuple[Any, Any]]:
    """All detections, without duplicates, and the labels of each image."""
    import supervision as sv

    dataset = sv.DetectionDataset.from_coco(str(split_dir), str(split_dir / "_annotations.coco.json"))
    return [(model.predict(path, threshold=0.0).with_nms(0.5), labels) for path, _, labels in dataset]


def score(
    images: list[tuple[Any, Any]], confidence: float, class_ids: Iterable[int] = range(len(CLASS_NAMES))
) -> dict[str, float]:
    counts = [
        match_groups(
            boxes.xyxy[(boxes.class_id == class_id) & (boxes.confidence >= confidence)],
            labels.xyxy[labels.class_id == class_id],
        )
        for boxes, labels in images
        for class_id in class_ids
    ]
    correct, predictions, found, labeled = np.sum(counts, axis=0).tolist()
    precision = correct / max(predictions, 1)
    recall = found / max(labeled, 1)
    f1 = 2 * precision * recall / (precision + recall) if correct else 0.0
    return {"f1": f1, "precision": precision, "recall": recall}


def find_best_thresholds(images: list[tuple[Any, Any]]) -> dict[str, dict[str, float]]:
    """Confidence threshold with the highest F1 for each class, from 0.05 to 0.95."""
    best = {}
    for class_id, name in enumerate(CLASS_NAMES):
        f1, threshold = max((score(images, i / 20, [class_id])["f1"], i / 20) for i in range(1, 20))
        label_count = sum(int((labels.class_id == class_id).sum()) for _, labels in images)
        best[name] = {"threshold": threshold, "f1": f1, "labels": label_count}
    return best
