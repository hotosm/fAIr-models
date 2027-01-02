"""Water-mask decoding and geospatial polygonization for the ResNet34 U-Net."""

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rasterio.features
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.warp import reproject, transform_geom
from scipy import ndimage
from scipy.special import expit

MODEL_INPUT_SIZE = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_MIN_POLYGON_PX = 4


def normalise(chw: np.ndarray) -> np.ndarray:
    """ImageNet-normalise a CHW float array in [0, 1]."""
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(IMAGENET_STD, dtype=np.float32)[:, None, None]
    return (chw - mean) / std


def model_input(chip: np.ndarray) -> np.ndarray:
    """Convert a uint8 RGB chip (3,H,W) to (1,3,H,W) float32 model input."""
    chip = np.asarray(chip)
    if chip.ndim != 3 or chip.shape[0] != 3:
        raise ValueError(f"Expected RGB chip shaped (3,H,W), got {chip.shape}")
    return np.ascontiguousarray(
        normalise(chip.astype(np.float32) / 255.0)[None],
        dtype=np.float32,
    )


def decode_logits(
    logits: np.ndarray,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> np.ndarray:
    """Decode one-channel logits to a uint8 water mask (H,W), where 1 means water."""
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim == 4:
        if logits.shape[0] != 1:
            raise ValueError("decode_logits expects one image at a time")
        logits = logits[0]
    if logits.ndim == 3:
        if logits.shape[0] != 1:
            raise ValueError(f"Expected one output channel, got {logits.shape}")
        logits = logits[0]
    if logits.ndim != 2:
        raise ValueError(f"Expected logits shaped (H,W) or (1,H,W), got {logits.shape}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    return (expit(logits) >= threshold).astype(np.uint8)


def mosaic(img_paths: list[Path]) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    """Merge georeferenced RGB chips; return image (3,H,W), coverage, transform, CRS."""
    if not img_paths:
        raise FileNotFoundError("No input GeoTIFF chips found")
    sources = [rasterio.open(path) for path in img_paths]
    try:
        if any(src.count < 3 for src in sources):
            raise ValueError("Every input chip must contain at least 3 RGB bands")
        if len({str(src.crs) for src in sources}) > 1:
            raise ValueError("Input chips must share one CRS to be mosaicked")
        if sources[0].crs is None:
            raise ValueError("Input chips must have a CRS")
        image, transform = merge(sources, indexes=[1, 2, 3], dtype="uint8")
        covered = np.zeros(image.shape[1:], dtype=bool)
        for src in sources:
            source_valid = (src.dataset_mask() > 0).astype(np.uint8)
            destination = np.zeros(image.shape[1:], dtype=np.uint8)
            reproject(
                source=source_valid,
                destination=destination,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=src.crs,
                resampling=Resampling.nearest,
            )
            # Union coverage across chips; a valid overlapping chip must not be
            # invalidated by a nodata pixel in another chip.
            covered |= destination > 0
        return image.astype(np.uint8), covered, transform, sources[0].crs
    finally:
        for src in sources:
            src.close()


def hann_window(size: int) -> np.ndarray:
    """2-D Hann weights for blending overlapping prediction windows."""
    w = np.sin(np.pi * np.arange(size, dtype=np.float64) / size) ** 2
    return np.outer(w, w).astype(np.float64)


def sliding_probabilities(
    session: Any,
    image: np.ndarray,
    stride: int = MODEL_INPUT_SIZE // 2,
    batch_size: int = 8,
) -> np.ndarray:
    """Predict a uint8 RGB mosaic (3,H,W), blending overlapping windows."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"Expected image shaped (3,H,W), got {image.shape}")
    if not 1 <= stride <= MODEL_INPUT_SIZE:
        raise ValueError(f"stride must be in [1, {MODEL_INPUT_SIZE}]")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    _, height, width = image.shape
    size = MODEL_INPUT_SIZE
    step = stride
    pad_bottom = max(0, size - height)
    pad_right = max(0, size - width)
    padded = np.pad(
        image,
        ((0, 0), (0, pad_bottom), (0, pad_right)),
        mode="reflect" if min(height, width) > 1 else "edge",
    )

    ys = list(range(0, max(1, padded.shape[1] - size + 1), step))
    xs = list(range(0, max(1, padded.shape[2] - size + 1), step))
    if ys[-1] != padded.shape[1] - size:
        ys.append(padded.shape[1] - size)
    if xs[-1] != padded.shape[2] - size:
        xs.append(padded.shape[2] - size)
    jobs = [(y, x) for y in ys for x in xs]

    weights = np.maximum(hann_window(size), 1e-6)
    total = np.zeros(padded.shape[1:], dtype=np.float64)
    probability_sum = np.zeros_like(total)
    input_name = session.get_inputs()[0].name

    for start in range(0, len(jobs), batch_size):
        batch_jobs = jobs[start : start + batch_size]
        batch = np.concatenate([model_input(padded[:, y : y + size, x : x + size]) for y, x in batch_jobs], axis=0)
        outputs = session.run(None, {input_name: np.ascontiguousarray(batch)})[0]
        outputs = np.asarray(outputs, dtype=np.float32)
        if outputs.ndim != 4 or outputs.shape[1] != 1:
            raise ValueError(f"Expected ONNX output (N,1,H,W), got {outputs.shape}")
        probabilities = expit(outputs[:, 0])
        if probabilities.shape[1:] != (size, size):
            raise ValueError(f"Expected output windows {(size, size)}, got {probabilities.shape[1:]}")
        for (y, x), probability in zip(batch_jobs, probabilities, strict=True):
            probability_sum[y : y + size, x : x + size] += probability * weights
            total[y : y + size, x : x + size] += weights

    return (probability_sum / np.maximum(total, 1e-12))[:height, :width].astype(np.float32)


def vectorize_water(
    mask: np.ndarray,
    probability: np.ndarray,
    transform: Any,
    crs: Any,
    min_polygon_px: int = DEFAULT_MIN_POLYGON_PX,
) -> list[dict[str, Any]]:
    """Polygonize connected water regions, with mean probability confidence."""
    if min_polygon_px < 1:
        raise ValueError("min_polygon_px must be at least 1")
    labels, count = ndimage.label(mask.astype(bool))
    if count == 0:
        return []
    sizes = np.bincount(labels.ravel())
    keep = np.flatnonzero(sizes >= min_polygon_px)
    keep = keep[keep != 0]
    if keep.size == 0:
        return []
    filtered = np.where(np.isin(labels, keep), labels, 0).astype(np.int32)
    ids = np.unique(filtered)
    scores = ndimage.mean(probability, labels=filtered, index=ids)
    score_by_id = {int(i): float(s) for i, s in zip(ids, scores, strict=True) if i != 0}

    features = []
    for geom, value in rasterio.features.shapes(filtered, mask=filtered > 0, transform=transform):
        label_id = int(value)
        if crs is not None and str(crs).upper() not in ("EPSG:4326", "OGC:CRS84"):
            geom = transform_geom(crs, "EPSG:4326", geom, precision=7)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "class": 1,
                    "class_name": "water",
                    "confidence": round(score_by_id[label_id], 4),
                    "area_pixels": int(sizes[label_id]),
                },
                "geometry": geom,
            }
        )
    return features


def predict_chips(
    session: Any,
    img_paths: list[Path],
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    min_polygon_px: int = DEFAULT_MIN_POLYGON_PX,
    stride: int = MODEL_INPUT_SIZE // 2,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Mosaic chips, infer a water mask, and return connected water polygons."""
    image, covered, transform, crs = mosaic(img_paths)
    probability = sliding_probabilities(session, image, stride=stride, batch_size=batch_size)
    probability[~covered] = 0.0
    mask = (probability >= threshold).astype(np.uint8)
    features = vectorize_water(mask, probability, transform, crs, min_polygon_px)
    return {"type": "FeatureCollection", "features": features}
