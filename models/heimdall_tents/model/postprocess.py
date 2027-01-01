"""Convert tent probabilities to georeferenced polygon predictions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def tent_polygons(
    probability: np.ndarray,
    transform: Any,
    source_crs: Any,
    *,
    valid_mask: np.ndarray | None = None,
    confidence_threshold: float = 0.5,
    min_pixels: int = 1,
) -> list[dict[str, Any]]:
    """Return one WGS84 feature per connected tent region."""
    from rasterio.features import geometry_mask, shapes
    from rasterio.warp import transform_geom

    probability = np.asarray(probability, dtype=np.float32)
    if probability.ndim != 2 or min(probability.shape) == 0:
        raise ValueError("Tent probabilities must be a nonempty 2D array")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Tent probabilities must be finite and in [0, 1]")
    if not np.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be in [0, 1]")
    if isinstance(min_pixels, bool) or not isinstance(min_pixels, int) or min_pixels < 1:
        raise ValueError("min_pixels must be a positive integer")
    if source_crs is None:
        raise ValueError("A source CRS is required for WGS84 output")

    if valid_mask is None:
        valid = np.ones(probability.shape, dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != probability.shape:
            raise ValueError("valid_mask must match the probability grid")
    positive = (probability >= confidence_threshold) & valid
    if not positive.any():
        return []

    features = []
    for geometry, value in shapes(positive.astype(np.uint8), mask=positive, transform=transform, connectivity=4):
        if value != 1:
            continue
        region = geometry_mask([geometry], out_shape=positive.shape, transform=transform, invert=True)
        region &= positive
        pixel_count = int(region.sum())
        if pixel_count < min_pixels:
            continue
        score = float(probability[region].mean())
        features.append(
            {
                "type": "Feature",
                "properties": {"class": 1, "confidence": score},
                "geometry": transform_geom(source_crs, "EPSG:4326", geometry),
            }
        )
    return features


def feature_collection(features: list[Mapping[str, Any]]) -> dict[str, Any]:
    return {"type": "FeatureCollection", "features": list(features)}
