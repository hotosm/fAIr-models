"""Training targets, losses and metrics of the base model's training run (R5). All ignore nodata pixels.

Loss per head: label-smoothed, edge-weighted mask BCE + batch Dice + boundary BCE (pos_weight 8) + Huber on the signed
distance; total = main + 0.218 x aux. Metrics: pixel IoU, precision, recall, F1, boundary IoU (3 px band), and
precision, recall and F1 of the water polygons matched at IoU > 0.5.
"""

from typing import Any

import numpy as np
from scipy import ndimage

from . import data

BOUNDARY_WIDTH = 2  # px, boundary target
DISTANCE_CLIP = 15.0  # px, signed-distance target
LABEL_SMOOTHING = 0.05
AUX_LOSS_WEIGHT = 0.218
BOUNDARY_LOSS_WEIGHT = 0.268
DISTANCE_LOSS_WEIGHT = 0.472
BOUNDARY_POS_WEIGHT = 8.0
EDGE_ALPHA = 4.0  # mask BCE weight w = 1 + alpha * exp(-d^2 / (2 sigma^2)), d = px distance to the shoreline
EDGE_SIGMA = 3.0
BOUNDARY_IOU_PX = 3
POLYGON_MATCH_IOU = 0.5  # above 0.5 a match is unique
THRESHOLD_GRID = tuple(round(t, 2) for t in np.arange(0.30, 0.701, 0.05))


# ----------------------------------------------------------------------------- targets (numpy)


def boundary_band(mask: np.ndarray, width: int = BOUNDARY_WIDTH) -> np.ndarray:
    if not mask.any():
        return np.zeros(mask.shape, np.float32)
    eroded = ndimage.binary_erosion(mask.astype(bool), iterations=max(1, width))
    return (mask.astype(bool) & ~eroded).astype(np.float32)


def signed_distance(mask: np.ndarray, clip: float = DISTANCE_CLIP) -> np.ndarray:
    m = mask.astype(bool)
    if not m.any() or m.all():
        return np.zeros(mask.shape, np.float32)
    inner = ndimage.distance_transform_edt(m)
    outer = ndimage.distance_transform_edt(~m)
    return (np.clip(inner - outer, -clip, clip) / clip).astype(np.float32)


# ----------------------------------------------------------------------------- losses (torch)


def edge_weight(batch: dict[str, Any]) -> Any:
    """1 + alpha * exp(-d^2 / 2 sigma^2), d = px distance to the shoreline; 1 on chips with no shoreline."""
    import torch

    d = batch["distance"].abs() * DISTANCE_CLIP
    w = 1.0 + EDGE_ALPHA * torch.exp(-(d**2) / (2 * EDGE_SIGMA**2))
    has_edge = batch["boundary"].flatten(1).amax(1) > 0
    return torch.where(has_edge[:, None, None], w, torch.ones_like(w))


def head_terms(logits: Any, batch: dict[str, Any]) -> dict[str, Any]:
    """Raw loss terms for one head. Dice is kept as its sums so it can be pooled per batch or over an epoch."""
    import torch
    import torch.nn.functional as F

    logits = logits.float()
    valid = batch["valid_mask"]
    n_valid = valid.sum().clamp_min(1.0)
    mask = batch["mask"]
    target = mask * (1 - LABEL_SMOOTHING) + 0.5 * LABEL_SMOOTHING
    bce = F.binary_cross_entropy_with_logits(logits[:, 0], target, reduction="none")
    w = valid * edge_weight(batch)
    mask_bce = (bce * w).sum() / w.sum().clamp_min(1.0)
    p, t = torch.sigmoid(logits[:, 0]) * valid, mask * valid
    pos_w = torch.tensor(BOUNDARY_POS_WEIGHT, device=logits.device)
    bnd = F.binary_cross_entropy_with_logits(logits[:, 1], batch["boundary"], pos_weight=pos_w, reduction="none")
    bnd = (bnd * valid).sum() / n_valid
    dist = F.huber_loss(torch.tanh(logits[:, 2]), batch["distance"], delta=1.0, reduction="none")
    dist = (dist * valid).sum() / n_valid
    return {"bce": mask_bce, "inter": (p * t).sum(), "psum": p.sum(), "tsum": t.sum(), "bnd": bnd, "dist": dist}


def dice_from(inter: Any, psum: Any, tsum: Any) -> Any:
    return 1 - (2 * inter + 1.0) / (psum + tsum + 1.0)


def combine(bce: Any, dice: Any, bnd: Any, dist: Any) -> Any:
    return bce + dice + BOUNDARY_LOSS_WEIGHT * bnd + DISTANCE_LOSS_WEIGHT * dist


def head_loss(logits: Any, batch: dict[str, Any]) -> Any:
    t = head_terms(logits, batch)
    return combine(t["bce"], dice_from(t["inter"], t["psum"], t["tsum"]), t["bnd"], t["dist"])


def total_loss(out: tuple[Any, Any], batch: dict[str, Any]) -> Any:
    main, aux = out
    return head_loss(main, batch) + AUX_LOSS_WEIGHT * head_loss(aux, batch)


class EpochLoss:
    """Loss over a whole eval pass (main + aux) with Dice pooled over the epoch, not per batch: with an unshuffled
    loader many batches have no water and per-batch Dice is ~1 on those whatever the prediction."""

    KEYS = ("bce", "inter", "psum", "tsum", "bnd", "dist")

    def __init__(self) -> None:
        self.acc = [dict.fromkeys(self.KEYS, 0.0) for _ in range(2)]
        self.n = 0

    def add(self, out: tuple[Any, Any], batch: dict[str, Any]) -> None:
        for a, logits in zip(self.acc, out, strict=True):
            for k, v in head_terms(logits, batch).items():
                a[k] += float(v.item())
        self.n += 1

    def result(self) -> float:
        n, heads = max(self.n, 1), []
        for a in self.acc:
            heads.append(
                combine(a["bce"] / n, dice_from(a["inter"], a["psum"], a["tsum"]), a["bnd"] / n, a["dist"] / n)
            )
        return float(heads[0] + AUX_LOSS_WEIGHT * heads[1])


# ----------------------------------------------------------------------------- metrics (numpy)


def counts(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> tuple[int, int, int]:
    return int((pred & gt & valid).sum()), int((pred & ~gt & valid).sum()), int((~pred & gt & valid).sum())


def scores(tp: int, fp: int, fn: int) -> dict[str, float]:
    """IoU, precision, recall and F1. An empty denominator counts as perfect (nothing to find, nothing found)."""
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1}


def shore_band(m: np.ndarray, px: int) -> np.ndarray:
    """Water pixels within px of the shoreline; the chip edge is not a shoreline."""
    if not m.any():
        return m
    return m & ~ndimage.binary_erosion(m, iterations=px, border_value=1)


def boundary_iou(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, px: int = BOUNDARY_IOU_PX) -> float:
    inter = union = 0
    for p, g, v in zip(pred, gt, valid, strict=True):
        pb, gb = shore_band(p, px), shore_band(g, px)
        inter += int((pb & gb & v).sum())
        union += int(((pb | gb) & v).sum())
    return inter / union if union else 1.0


def polygon_counts(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, min_area_px: int) -> tuple[int, int, int]:
    """Matched, unmatched predicted and unmatched labelled water polygons, pooled over the chips. A polygon is a
    connected region of one chip, found as `predict` finds it: predicted regions under `min_area_px` are dropped."""
    tp = n_pred = n_true = 0
    for p, g, v in zip(pred, gt, valid, strict=True):
        pred_ids, true_ids = data.regions(p & v, min_area_px), data.regions(g & v, 0)
        width = int(true_ids.max()) + 1
        shape = (int(pred_ids.max()) + 1, width)
        pairs = np.bincount((pred_ids.astype(np.int64) * width + true_ids).ravel(), minlength=shape[0] * width)
        pairs = pairs.reshape(shape)
        area_pred, area_true = pairs.sum(1)[1:, None], pairs.sum(0)[None, 1:]
        inter = pairs[1:, 1:]
        iou = inter / np.maximum(area_pred + area_true - inter, 1)
        tp += int((iou > POLYGON_MATCH_IOU).sum())
        n_pred += int((area_pred > 0).sum())
        n_true += int((area_true > 0).sum())
    return tp, n_pred - tp, n_true - tp


def metrics(
    probs: np.ndarray, gt: np.ndarray, valid: np.ndarray, threshold: float, min_area_px: int
) -> dict[str, float]:
    """The metric keys of `fair:metrics_spec`, at `threshold` and `min_area_px`."""
    pred = probs >= threshold
    s = scores(*counts(pred, gt, valid))
    polygons = scores(*polygon_counts(pred, gt, valid, min_area_px))
    return {
        "water_iou": s["iou"],
        "water_precision": s["precision"],
        "water_recall": s["recall"],
        "water_f1": s["f1"],
        "boundary_iou": boundary_iou(pred, gt, valid),
        "polygon_precision": polygons["precision"],
        "polygon_recall": polygons["recall"],
        "polygon_f1": polygons["f1"],
    }


def pick_threshold(probs: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    """The THRESHOLD_GRID value with the highest IoU (ties: closest to 0.5), and that IoU."""
    best = max(THRESHOLD_GRID, key=lambda t: (scores(*counts(probs >= t, gt, valid))["iou"], -abs(t - 0.5)))
    return float(best), scores(*counts(probs >= best, gt, valid))["iou"]
