from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import ColorInterp
from rasterio.windows import Window
from shapely import transform, union_all
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

from .core.config import INFERENCE_DEFAULTS, MEAN, NUM_CLASSES, STD, settings
from .core.postprocess import finalize_features, polygons


def chip_paths(root):
    root = Path(root)
    paths = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in (".tif", ".tiff"))
    if not paths:
        raise ValueError(f"No GeoTIFF imagery found in {root}")
    return paths


def normalize(rgb):
    mean = np.asarray(MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(STD, dtype=np.float32)[:, None, None]
    return np.ascontiguousarray((rgb.astype(np.float32) / 255.0 - mean) / std)


def read_window(source, window):
    rgb_or_rgba = source.count == 3 or (source.count == 4 and source.colorinterp[3] == ColorInterp.alpha)
    if not rgb_or_rgba or any(dtype != "uint8" for dtype in source.dtypes):
        raise ValueError("Expected uint8 RGB imagery with an optional alpha band")
    if source.crs is None:
        raise ValueError("Imagery must have a CRS")
    rgb = source.read([1, 2, 3], window=window)
    valid = np.all(source.read_masks([1, 2, 3], window=window) > 0, axis=0)
    h, w = valid.shape
    padded = np.pad(rgb, ((0, 0), (0, 256 - h), (0, 256 - w)), mode="edge")
    return normalize(padded)[None], valid


def preprocess(image_path: Any) -> Any:
    with rasterio.open(image_path) as source:
        if source.shape != (256, 256):
            raise ValueError("preprocess expects one 256 x 256 chip")
        return read_window(source, Window.from_slices((0, 256), (0, 256)))[0]


def postprocess(raw_output: Any) -> Any:
    logits = np.asarray(raw_output, dtype=np.float32)
    if logits.ndim != 4 or logits.shape[1:] != (NUM_CLASSES, 256, 256):
        raise ValueError(f"Unexpected model output shape: {logits.shape}")
    if not np.isfinite(logits).all():
        raise ValueError("Model returned non-finite logits")
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def _extract(
    session: Any, input_images: dict[str, str], params: dict[str, Any], *, bbox=None
) -> tuple[list[dict[str, Any]], BaseGeometry]:
    if set(input_images) != {"image"}:
        raise ValueError("Expected exactly one input named image")
    options = settings(params, INFERENCE_DEFAULTS)
    features = []
    footprints = []
    clip = box(*bbox) if bbox is not None else None
    for path in chip_paths(input_images["image"]):
        with rasterio.open(path) as source:
            for top in range(0, source.height, 256):
                for left in range(0, source.width, 256):
                    window = Window.from_slices(
                        (top, min(top + 256, source.height)),
                        (left, min(left + 256, source.width)),
                    )
                    image, valid = read_window(source, window)
                    if not valid.any():
                        continue
                    affine = source.window_transform(window)
                    h, w = valid.shape
                    footprint = Polygon([affine @ xy for xy in ((0, 0), (w, 0), (w, h), (0, h))])
                    footprints.append(
                        transform(
                            footprint,
                            Transformer.from_crs(source.crs, 4326, always_xy=True).transform,
                            interleaved=False,
                        )
                    )
                    output = session.run(None, {session.get_inputs()[0].name: image})[0]
                    probabilities = postprocess(output)[0, :, : valid.shape[0], : valid.shape[1]]
                    for class_id, prefix in ((0, ""), (3, "review_")):
                        parts = polygons(
                            probabilities,
                            valid,
                            source.crs,
                            source.window_transform(window),
                            class_id,
                            options[prefix + "confidence_threshold"],
                            0,  # Filter only after joining all available chip predictions.
                        )
                        features.extend(parts)
    coverage = union_all(footprints)
    if clip is not None:
        coverage = coverage.intersection(clip)
    return features, coverage


def predict_fragments(session, input_images, params):
    """Emit chip-local geometry so block ownership cannot discard a joined surface."""
    features, _ = _extract(session, input_images, params)
    return {"type": "FeatureCollection", "features": features}


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any], *, bbox=None) -> dict[str, Any]:
    options = settings(params, INFERENCE_DEFAULTS)
    features, coverage = _extract(session, input_images, params, bbox=bbox)
    clip = box(*bbox) if bbox is not None else None
    return finalize_features(
        features,
        {0: options["min_area_m2"], 3: options["review_min_area_m2"]},
        options["simplify_tolerance_m"],
        clip=clip,
        coverage=None if options["finalize_output"] else coverage,
        min_width_m=options["min_width_m"],
        connection_width_m=options["connection_width_m"],
    )
