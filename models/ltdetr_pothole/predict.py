"""Prediction for ltdetr-pothole. Serving imports this module, so it imports nothing from ZenML."""

import functools
from pathlib import Path
from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

POTHOLE_VALUE = 1


@functools.cache
def _config() -> Any:
    from pothole_detr.config import load

    return load()


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Pothole boxes in EPSG:4326 over the area the chips cover, read at the model's 2 cm resolution."""
    from pothole_detr.predict import predict as detect_potholes

    directory = Path(resolve_directory(input_images[IMAGE_INPUT], "*.tif*"))
    chips = sorted(path for path in directory.rglob("*.tif*") if path.suffix.lower() in (".tif", ".tiff"))
    if not chips:
        raise ValueError(f"no GeoTIFF in {directory}")
    config = _config()
    threshold = float(params["confidence_threshold"])
    potholes = detect_potholes(session, chips, threshold, config.tiling, config.evaluation.overlap_iou)
    # fAIr reads `class` as the `classification:classes` value; the package names the class instead.
    for feature in potholes["features"]:
        feature["properties"]["class"] = POTHOLE_VALUE
    return potholes


def preprocess(image_path: Any) -> Any:
    """The first model window of one RGB chip resampled to 2 cm, as a (1, 3, 1024, 1024) float32 input in 0..1."""
    import numpy as np
    from pothole_detr.data import read_image, windows

    tiling = _config().tiling
    _, _, pixels = next(windows(read_image([image_path], tiling), tiling))
    return (pixels.astype(np.float32) / 255)[np.newaxis]


def postprocess(raw_output: Any) -> Any:
    """Window pixel boxes (x1, y1, x2, y2) and scores from the (logits, boxes) ONNX outputs of one window."""
    from pothole_detr.predict import decode, drop_overlaps

    config = _config()
    logits, boxes = raw_output
    boxes, scores = decode(logits, boxes, config.tiling.window)
    if config.evaluation.overlap_iou is None:
        return boxes, scores
    kept = drop_overlaps(boxes, scores, config.evaluation.overlap_iou)
    return boxes[kept], scores[kept]
