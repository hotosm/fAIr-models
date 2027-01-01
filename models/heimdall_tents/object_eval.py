"""Class-aware polygon evaluation; never infer instances from semantic truth masks."""

import hashlib
import json
from pathlib import Path

import numpy as np
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union

OBJECT_KEYS = ("tent_object_precision", "tent_object_recall", "tent_object_f1")


def compare_objects(truth, predictions, domain, ignored=None):
    """Input geometries are EPSG:3857. One-to-one polymetrics matching at IoU >= .5.

    Objects touching ROI edges or any ignore region are censored whole, not clipped.
    Wrong classes cannot match. Empty denominators are undefined, never perfect.
    """
    import geopandas as gpd
    from polymetrics import evaluate

    ignored = ignored if ignored is not None else unary_union([])

    def valid(rows):
        for row in rows:
            g = row["geometry"]
            c = row["class"]
            if g.is_empty or not g.is_valid or g.geom_type != "Polygon" or type(c) is not int or c < 1:
                raise ValueError("Reviewed distinct Polygon instances and positive integer classes required")

    valid(truth)
    valid(predictions)

    def censored(g):
        return not domain.contains(g) or g.intersects(domain.boundary) or g.intersects(ignored)

    excluded_truth = [x for x in truth if censored(x["geometry"])]
    kept_truth = [x for x in truth if not censored(x["geometry"])]
    protected = unary_union([x["geometry"] for x in excluded_truth])
    kept_pred = [x for x in predictions if not censored(x["geometry"]) and not x["geometry"].intersects(protected)]
    tp = fp = fn = 0
    weighted_iou = 0.0
    for cls in sorted({x["class"] for x in kept_truth + kept_pred}):
        t = [x["geometry"] for x in kept_truth if x["class"] == cls]
        p = [x["geometry"] for x in kept_pred if x["class"] == cls]
        if not t:
            fp += len(p)
            continue
        if not p:
            fn += len(t)
            continue
        result = evaluate(
            gpd.GeoDataFrame(geometry=t, crs=3857),
            gpd.GeoDataFrame(geometry=p, crs=3857),
            iou_threshold=0.5,
            compute_map=False,
        )
        tp += result.tp
        fp += result.fp
        fn += result.fn
        weighted_iou += result.mean_iou * result.tp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "censored_truth": len(excluded_truth),
        "censored_predictions": len(predictions) - len(kept_pred),
        "matched_iou_sum": weighted_iou,
        "scope": "one-to-one same-class polymetrics IoU>=0.5; any censored overlap abstains; EPSG:3857 area",
    }


def object_metrics(counts):
    tp, fp, fn = (counts[k] for k in ["tp", "fp", "fn"])
    if not tp + fn:
        return {}  # No eligible positive instance truth: no object quality claim.
    return dict(
        zip(OBJECT_KEYS, [tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)], strict=True)
    )


def score_objects(model, paths, labels_path, names, hp):
    """Require a hash-bound, explicitly reviewed instance sidecar or abstain."""
    import rasterio
    import torch
    from pyproj import Transformer
    from rasterio.features import shapes

    from .fair_data import label_features, read_chip
    from .model.core import preprocess_rgb
    from .model.postprocess import tent_polygons

    labels = Path(labels_path)
    if labels.is_dir():
        files = list(labels.glob("*.geojson"))
        if len(files) != 1:
            raise ValueError("Exactly one label GeoJSON required")
        labels = files[0]
    sidecar = labels.parent / "instance_review.json"
    expected = hp.get("instance_review_sha256")
    if not sidecar.exists() and not expected:
        return {}, {
            "status": "abstain",
            "reason": "No reviewed instance truth; semantic masks do not define tent instances",
        }
    if not sidecar.exists() or hashlib.sha256(sidecar.read_bytes()).hexdigest() != expected:
        raise ValueError("Instance review fingerprint mismatch")
    review = json.loads(sidecar.read_text())
    if (
        review.get("accepted") is not True
        or review.get("labels_sha256") != hashlib.sha256(labels.read_bytes()).hexdigest()
    ):
        raise ValueError("Instance truth review is unaccepted or stale")
    if not set(names).issubset(set(review["complete_chip_names"])):
        return {}, {"status": "abstain", "reason": "Evaluation includes chips without complete reviewed instance truth"}
    document = json.loads(labels.read_text())
    features = label_features(labels, licensed_complete_grid=hp.get("licensed_complete_grid") is True)
    truth = []
    ids = set()
    project = Transformer.from_crs(4326, 3857, always_xy=True).transform
    for f, (_, value) in zip(document["features"], features, strict=True):
        if value == 1:
            ident = f["properties"].get("instance_id")
            if not isinstance(ident, str) or not ident or ident in ids:
                return {}, {"status": "abstain", "reason": "Distinct reviewed instance IDs are missing or ambiguous"}
            truth.append({"geometry": transform(project, shape(f["geometry"])), "class": 1})
            ids.add(ident)
    paths = {p.name: p for p in paths}
    counts = {k: 0 for k in ["tp", "fp", "fn", "censored_truth", "censored_predictions", "matched_iou_sum"]}
    model.eval()
    with torch.inference_mode():
        for name in names:
            image, y = read_chip(paths[name], features)
            with rasterio.open(paths[name]) as ds:
                to_map = Transformer.from_crs(ds.crs, 3857, always_xy=True).transform
                domain = transform(to_map, box(*ds.bounds))
                grid = ds.transform
                crs = ds.crs
            ignored = unary_union(
                [transform(to_map, shape(g)) for g, v in shapes((y == 255).astype("uint8"), transform=grid) if v == 1]
            )
            local_truth = [x for x in truth if x["geometry"].intersects(domain)]
            if any(x["geometry"].geom_type != "Polygon" for x in local_truth):
                return {}, {"status": "abstain", "reason": "Multipart truth does not establish distinct tents"}
            logits = model(torch.from_numpy(preprocess_rgb(image)[None]))
            probability = logits.softmax(1)[0, 1].cpu().numpy()
            # Same polygonizer, threshold and area filter as serving. Do not mask ignored
            # pixels before polygonization: that would create artificial fragments.
            predicted = tent_polygons(
                probability, grid, crs, valid_mask=np.ones(y.shape, bool), confidence_threshold=0.5, min_pixels=50
            )
            pred = [
                {"geometry": transform(project, shape(f["geometry"])), "class": int(f["properties"]["class"])}
                for f in predicted
            ]
            row = compare_objects(local_truth, pred, domain, ignored)
            for k in counts:
                counts[k] += row[k]
    metrics = object_metrics(counts)
    return metrics, {
        "status": "scored" if metrics else "abstain",
        "reason": None if metrics else "No uncensored positive instance truth",
        "counts": counts,
        "mean_matched_polygon_iou": counts["matched_iou_sum"] / counts["tp"] if counts["tp"] else None,
        "iou_threshold": 0.5,
        "min_pixels": 50,
        "matching": "polymetrics-0.2.2; per-class one-to-one; no mAP or boundary accuracy claim",
        "review_sha256": expected,
    }
