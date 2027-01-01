import numpy as np
import rasterio
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from shapely import STRtree, transform
from shapely.geometry import Polygon, shape

from ..predict import postprocess, preprocess
from .config import CLASS_NAMES, IGNORE, INFERENCE_DEFAULTS, NUM_CLASSES, settings
from .postprocess import finalize_features, polygons


def object_matches(truth, predicted):
    if not truth or not predicted:
        return []
    iou = np.zeros((len(truth), len(predicted)))
    for i, reference in enumerate(truth):
        for j, prediction in enumerate(predicted):
            intersection = reference.intersection(prediction).area
            if intersection:
                iou[i, j] = intersection / (reference.area + prediction.area - intersection)
    eligible = iou > 0.5
    # Match as many qualifying objects as possible before maximizing their IoU.
    rows, columns = linear_sum_assignment(eligible * (min(iou.shape) + 1) + iou, maximize=True)
    return [(int(i), int(j)) for i, j in zip(rows, columns, strict=True) if eligible[i, j]]


def object_counts(truth, predicted):
    matches = len(object_matches(truth, predicted))
    return np.array([matches, len(predicted) - matches, len(truth) - matches], dtype=np.int64)


def metrics_from_counts(counts):
    confusion = np.array(
        [[counts.get(f"cm_{i}_{j}", 0) for j in range(NUM_CLASSES)] for i in range(NUM_CLASSES)], dtype=float
    )
    if not confusion.sum():
        raise ValueError("Evaluation split has no labeled pixels")
    tp = np.diag(confusion)
    actual, predicted = confusion.sum(1), confusion.sum(0)
    union = actual + predicted - tp
    iou = np.divide(tp, union, out=np.zeros(NUM_CLASSES), where=union > 0)
    precision = np.divide(tp, predicted, out=np.zeros(NUM_CLASSES), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros(NUM_CLASSES), where=actual > 0)
    metrics = {"pixel_accuracy": float(tp.sum() / confusion.sum()), "mean_iou": float(iou[union > 0].mean())}
    for i, name in enumerate(CLASS_NAMES):
        metrics[f"{name}_iou"] = float(iou[i])
        metrics[f"{name}_precision"] = float(precision[i])
        metrics[f"{name}_recall"] = float(recall[i])
        metrics[f"{name}_f1"] = float(2 * tp[i] / (actual[i] + predicted[i])) if actual[i] + predicted[i] else 0.0
    for class_id in (0, 3):
        name = CLASS_NAMES[class_id]
        matched, false_positive, missed = (counts.get(f"object_{class_id}_{key}", 0) for key in ("tp", "fp", "fn"))
        metrics[f"{name}_polygon_precision"] = matched / (matched + false_positive) if matched + false_positive else 0.0
        metrics[f"{name}_polygon_recall"] = matched / (matched + missed) if matched + missed else 0.0
        metrics[f"{name}_polygon_f1"] = (
            2 * matched / (2 * matched + false_positive + missed) if 2 * matched + false_positive + missed else 0.0
        )
    return metrics


def evaluate(session, dataset, inference_params=None, *, return_counts=False):
    """Score known pixels; match joined objects only over completely labeled chips."""
    from fair.stac.splits import sum_counts

    options = settings(inference_params or {}, INFERENCE_DEFAULTS)
    counts, footprints = {}, {}
    truth_parts, prediction_parts = [], []
    for path in dataset.paths:
        target = dataset.mask(path)
        valid = target != IGNORE
        if not valid.any():
            continue
        logits = session.run(None, {session.get_inputs()[0].name: preprocess(path)})[0]
        probabilities = postprocess(logits)[0]
        predicted = probabilities.argmax(0)
        cm = np.bincount(target[valid] * NUM_CLASSES + predicted[valid], minlength=NUM_CLASSES**2).reshape(
            NUM_CLASSES, NUM_CLASSES
        )
        counts[path.name] = {f"cm_{i}_{j}": int(cm[i, j]) for i in range(NUM_CLASSES) for j in range(NUM_CLASSES)}
        with rasterio.open(path) as source:
            image_valid = np.all(source.read_masks([1, 2, 3]) > 0, axis=0)
            # Missing annotation is unknown cover, not an implied negative example.
            if not np.all(valid[image_valid]):
                continue
            reference = np.zeros_like(probabilities)
            for class_id in range(NUM_CLASSES):
                reference[class_id] = target == class_id
            forward = Transformer.from_crs(source.crs, 4326, always_xy=True).transform
            corners = [
                source.transform @ xy
                for xy in ((0, 0), (source.width, 0), (source.width, source.height), (0, source.height))
            ]
            footprints[path.name] = transform(Polygon(corners), forward, interleaved=False)
            for class_id, prefix in ((0, ""), (3, "review_")):
                truth_parts.extend(polygons(reference, valid, source.crs, source.transform, class_id, 0.5, 0))
                prediction_parts.extend(
                    polygons(
                        probabilities,
                        valid,
                        source.crs,
                        source.transform,
                        class_id,
                        options[prefix + "confidence_threshold"],
                        0,
                    )
                )
    limits = {0: options["min_area_m2"], 3: options["review_min_area_m2"]}
    truth = finalize_features(truth_parts, limits, 0, min_width_m=options["min_width_m"])["features"]
    predicted = finalize_features(
        prediction_parts,
        limits,
        options["simplify_tolerance_m"],
        min_width_m=options["min_width_m"],
        connection_width_m=options["connection_width_m"],
    )["features"]
    to_equal_area = Transformer.from_crs(4326, 6933, always_xy=True).transform
    names = sorted(footprints)
    tree = STRtree([footprints[name] for name in names])

    def record(geometry, class_id, event):
        point = geometry.representative_point()
        candidates = tree.query(point, predicate="dwithin", distance=1e-8)
        if not len(candidates):
            raise ValueError("A scored object lies outside the annotated evaluation area")
        name = names[min(candidates)]
        key = f"object_{class_id}_{event}"
        counts[name][key] = counts[name].get(key, 0) + 1

    for class_id in (0, 3):
        actual = [shape(f["geometry"]) for f in truth if f["properties"]["class"] == class_id]
        found = [shape(f["geometry"]) for f in predicted if f["properties"]["class"] == class_id]
        matches = object_matches(
            [transform(g, to_equal_area, interleaved=False) for g in actual],
            [transform(g, to_equal_area, interleaved=False) for g in found],
        )
        matched_truth, matched_predictions = {i for i, _ in matches}, {j for _, j in matches}
        # Assign each joined object once, so block intervals do not count chip fragments.
        for i, geometry in enumerate(actual):
            record(geometry, class_id, "tp" if i in matched_truth else "fn")
        for j, geometry in enumerate(found):
            if j not in matched_predictions:
                record(geometry, class_id, "fp")
    metrics = metrics_from_counts(sum_counts(counts))
    return (metrics, counts) if return_counts else metrics
