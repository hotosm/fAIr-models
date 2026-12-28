"""Serving-only prediction entry points. No training orchestration imports."""

from pathlib import Path
from typing import Any

from .fair_data import read_chip
from .model.core import preprocess_rgb
from .model.inference import predict_chips


def _chip_paths(location: str) -> list[Path]:
    root = Path(location)
    if not root.exists():
        # Optional remote resolver is part of the serving-safe fAIr utilities.
        from fair.utils.data import resolve_directory

        root = Path(resolve_directory(location, "OAM-*.tif*"))
    paths = [root] if root.is_file() else sorted({*root.rglob("OAM-*.tif"), *root.rglob("OAM-*.tiff")})
    if not paths:
        raise FileNotFoundError("No georeferenced RGB chips found")
    return paths


def preprocess(image_path: Any) -> Any:
    """Return an RGB chip as a normalized NCHW float32 tensor."""
    import numpy as np

    image, _ = read_chip(Path(image_path), [])
    return preprocess_rgb(image)[np.newaxis]


def postprocess(logits: Any, confidence_threshold: float = 0.5) -> Any:
    """Return a binary mask from two-class logits."""
    import numpy as np

    values = np.asarray(logits, dtype=np.float32)
    if values.ndim != 4 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite logits shaped [N, 2, H, W]")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be in [0, 1]")
    centered = values - values.max(axis=1, keepdims=True)
    probability = np.exp(centered)
    probability = probability[:, 1] / probability.sum(axis=1)
    return (probability >= confidence_threshold).astype(np.uint8)


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Return WGS84 tent polygons from fAIr RGB GeoTIFF chips."""
    # HOT's generic client supplies detector defaults to every model. This
    # binary segmenter emits only class 1 and performs no box suppression.
    options = {} if params is None else dict(params)
    iou = options.pop("iou_threshold", 0.45)
    minimum = options.pop("min_class_value", 1)
    if type(iou) not in (float, int) or iou != 0.45:
        raise ValueError("This segmenter does not support configurable box IoU suppression")
    if type(minimum) is not int or minimum != 1:
        raise ValueError("This segmenter emits only foreground class 1")
    return predict_chips(session, _chip_paths(input_images["image"]), options)
