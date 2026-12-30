"""Prediction for the rooftop tank detector. Serving imports this module, so it imports nothing from ZenML.

Each chip runs through the exported ONNX graph; confidence filtering and NMS run in numpy, and each box is
georeferenced to a WGS84 polygon.
"""

from pathlib import Path
from typing import Any

from fair.stac.inputs import IMAGE_INPUT

MODEL_INPUT_SIZE = 512  # fAIr chips are 256 px, upscaled 2x; tanks are ~20 px, so the model was trained at 512
CLASS_VALUE = 1  # `classification:classes` value of rooftop_tank in stac-item.json
MAX_DETECTIONS = 300  # boxes kept per chip after NMS
CHIP_SUFFIXES = (".tif", ".tiff")


def read_rgb(image_path: Any) -> Any:
    """First three bands of an 8-bit chip -> contiguous uint8 `(height, width, 3)` array."""
    import numpy as np
    import rasterio

    with rasterio.open(image_path) as src:
        arr = src.read([1, 2, 3])
    if arr.dtype != np.uint8:
        raise ValueError(f"{Path(image_path).name} is {arr.dtype}; expected 8-bit RGB (uint8)")
    return np.ascontiguousarray(np.transpose(arr, (1, 2, 0)))


def preprocess(image_path: Any, chip_size: int = MODEL_INPUT_SIZE) -> Any:
    """RGB chip -> float32 `(1, 3, chip_size, chip_size)` array in [0, 1]."""
    import numpy as np
    from PIL import Image

    rgb = read_rgb(image_path)
    if rgb.shape[:2] != (chip_size, chip_size):
        rgb = np.asarray(Image.fromarray(rgb, mode="RGB").resize((chip_size, chip_size), Image.Resampling.BILINEAR))
    return (rgb.transpose(2, 0, 1)[np.newaxis, ...] / 255.0).astype(np.float32)


def _box_iou(box: Any, boxes: Any) -> Any:
    import numpy as np

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def postprocess(
    raw_output: Any,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    max_detections: int = MAX_DETECTIONS,
) -> list[dict[str, Any]]:
    """ONNX `output0` of one chip -> boxes in model-input pixels after confidence filter and NMS.

    `raw_output` is `(1, 4 + num_classes, anchors)`: per anchor `cx, cy, w, h` then one score per class.
    """
    import numpy as np

    pred = np.asarray(raw_output, dtype=np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    pred = pred.T  # (anchors, 4 + num_classes)
    scores = pred[:, 4:].max(axis=1)
    class_ids = pred[:, 4:].argmax(axis=1)
    keep = scores >= confidence_threshold
    pred, scores, class_ids = pred[keep], scores[keep], class_ids[keep]
    if not len(pred):
        return []

    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    order = scores.argsort()[::-1]
    kept: list[int] = []
    while order.size and len(kept) < max_detections:
        best = int(order[0])
        kept.append(best)
        rest = order[1:]
        order = rest[_box_iou(boxes[best], boxes[rest]) <= iou_threshold]

    return [
        {
            "x1": float(boxes[i, 0]),
            "y1": float(boxes[i, 1]),
            "x2": float(boxes[i, 2]),
            "y2": float(boxes[i, 3]),
            "class": int(class_ids[i]),
            "confidence": float(scores[i]),
        }
        for i in kept
    ]


def chip_paths(directory: Path) -> list[Path]:
    if directory.is_file():
        return [directory]
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in CHIP_SUFFIXES)


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Run the ONNX detector on every chip and return WGS84 box polygons as a GeoJSON FeatureCollection."""
    import rasterio
    from pyproj import Transformer

    from fair.utils.data import resolve_directory

    if "confidence_threshold" not in params:
        raise ValueError("predict requires a 'confidence_threshold' parameter")
    confidence_threshold = float(params["confidence_threshold"])
    iou_threshold = float(params.get("iou_threshold", 0.5))

    model_input = session.get_inputs()[0]
    chip_size = model_input.shape[-1] if isinstance(model_input.shape[-1], int) else MODEL_INPUT_SIZE

    chips = chip_paths(resolve_directory(input_images[IMAGE_INPUT]))
    if not chips:
        raise FileNotFoundError(f"No georeferenced (.tif/.tiff) chips found in {input_images[IMAGE_INPUT]}")

    features: list[dict[str, Any]] = []
    for chip in chips:
        with rasterio.open(chip) as src:
            transform, crs, width, height = src.transform, src.crs, src.width, src.height
        raw = session.run(None, {model_input.name: preprocess(chip, chip_size)})[0]
        detections = postprocess(raw, confidence_threshold, iou_threshold)
        if not detections:
            continue

        to_wgs84 = None if crs is None or crs.to_epsg() == 4326 else Transformer.from_crs(crs, 4326, always_xy=True)
        sx, sy = width / chip_size, height / chip_size
        for det in detections:
            x1, x2 = max(det["x1"], 0.0) * sx, min(det["x2"], chip_size) * sx
            y1, y2 = max(det["y1"], 0.0) * sy, min(det["y2"], chip_size) * sy
            if x2 <= x1 or y2 <= y1:
                continue
            corners = [transform * (px, py) for px, py in ((x1, y2), (x2, y2), (x2, y1), (x1, y1))]
            if to_wgs84 is not None:
                corners = [to_wgs84.transform(x, y) for x, y in corners]
            ring = [[float(x), float(y)] for x, y in corners]
            features.append(
                {
                    "type": "Feature",
                    "properties": {"class": CLASS_VALUE, "confidence": round(det["confidence"], 4)},
                    "geometry": {"type": "Polygon", "coordinates": [[*ring, ring[0]]]},
                }
            )
    return {"type": "FeatureCollection", "features": features}
