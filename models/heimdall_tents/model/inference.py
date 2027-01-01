"""Run the tent segmenter on georeferenced RGB chips."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .core import preprocess_rgb
from .export import CHIP_SIZE
from .postprocess import feature_collection, tent_polygons


def predict_chips(
    session: Any,
    chip_paths: Iterable[str | Path],
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return tent polygons with confidence scores in WGS84."""
    import rasterio
    from rasterio.enums import ColorInterp

    params = {} if params is None else dict(params)
    unknown = set(params) - {"confidence_threshold", "min_pixels"}
    if unknown:
        raise ValueError(f"Unknown inference parameters: {sorted(unknown)}")
    threshold = float(params.get("confidence_threshold", 0.5))
    min_pixels = params.get("min_pixels", 50)
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError("The tent segmenter requires one RGB input")
    input_name = inputs[0].name

    paths = [Path(path) for path in chip_paths]
    if not paths:
        raise FileNotFoundError("No RGB chips were provided")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate RGB chip paths were provided")

    features = []
    for chip_path in paths:
        with rasterio.open(chip_path) as source:
            if source.count != 3 or any(dtype != "uint8" for dtype in source.dtypes):
                raise ValueError(f"{chip_path}: expected three uint8 RGB bands")
            if source.width != CHIP_SIZE or source.height != CHIP_SIZE:
                raise ValueError(f"{chip_path}: expected a {CHIP_SIZE}x{CHIP_SIZE} RGB chip")
            if source.crs is None:
                raise ValueError(f"{chip_path}: a source CRS is required")
            transform = source.transform
            if transform.is_identity or not np.isfinite(tuple(transform)[:6]).all() or transform.determinant == 0:
                raise ValueError(f"{chip_path}: a usable geotransform is required")
            channel_labels = tuple(source.colorinterp)
            rgb_labels = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
            if set(channel_labels) == set(rgb_labels):
                band_indexes = [channel_labels.index(label) + 1 for label in rgb_labels]
            elif channel_labels in {
                (ColorInterp.undefined,) * 3,
                (ColorInterp.gray, ColorInterp.undefined, ColorInterp.undefined),
            }:
                band_indexes = [1, 2, 3]
            else:
                raise ValueError(f"{chip_path}: bands have ambiguous RGB interpretation")
            rgb = np.moveaxis(source.read(band_indexes), 0, -1)
            valid = source.dataset_mask() > 0
            crs = source.crs
        tensor = preprocess_rgb(rgb)[np.newaxis]
        logits = np.asarray(session.run(None, {input_name: tensor})[0], dtype=np.float32)
        if logits.shape != (1, 2, rgb.shape[0], rgb.shape[1]):
            raise ValueError(f"{chip_path}: model returned an unexpected shape")
        if not np.isfinite(logits).all():
            raise ValueError(f"{chip_path}: model returned nonfinite logits")
        logits = logits[0] - logits[0].max(axis=0, keepdims=True)
        exp_logits = np.exp(logits)
        probability = exp_logits[1] / exp_logits.sum(axis=0)
        features.extend(
            tent_polygons(
                probability,
                transform,
                crs,
                valid_mask=valid,
                confidence_threshold=threshold,
                min_pixels=min_pixels,
            )
        )
    return feature_collection(features)
