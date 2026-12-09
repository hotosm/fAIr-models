"""Chips -> ONNX session -> GeoJSON, with numpy and rasterio only (the serving image has no torch).

Pre- and post-processing reproduce rfdetr's exported-model helpers (`rfdetr.export.inference.preprocess_to_nchw` and
`decode_detections`): bilinear resize to the model input with half-pixel centres and no antialiasing, /255, ImageNet
normalisation; per-class sigmoid, top-k over query/class pairs, strict `>` threshold, normalised cxcywh -> xyxy. The
parity is covered by the step tests, which compare both against rfdetr on random inputs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rasterio.warp
from rasterio.transform import Affine

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

from .params import InferenceParams, parse_inference_params
from .tiles import chip_paths, tile_transform

log = logging.getLogger(__name__)

INPUT_SIZE = 384  # RF-DETR-N input resolution; chips of any size are resized to it
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASS_INDEX = 0  # logit column of `solar_panel` (the other column is RF-DETR's unused no-object slot)
CLASS_VALUE = 1  # `classification:classes[].value` in the STAC item
WEB_MERCATOR = "EPSG:3857"
WGS84 = "EPSG:4326"
DETS_OUTPUT, LOGITS_OUTPUT = "dets", "labels"  # ONNX output names of the rfdetr exporter


def read_chip(path: str | Path) -> tuple[np.ndarray, Affine, str]:
    """RGB pixels `(H, W, 3)` uint8 of a chip with its affine transform and CRS (from the file, else its tile name)."""
    with rasterio.open(path) as src:
        if src.count < 3:
            raise ValueError(f"{path}: expected an RGB chip with at least 3 bands, found {src.count}")
        if src.dtypes[0] != "uint8":
            raise ValueError(f"{path}: expected 8-bit imagery, found {src.dtypes[0]}")
        pixels = src.read([1, 2, 3])
        transform, crs = src.transform, src.crs
    if crs is None or transform.is_identity:
        a, b, c, d, e, f = tile_transform(Path(path).name, pixels.shape[2], pixels.shape[1])
        transform, crs_text = Affine(a, b, c, d, e, f), WEB_MERCATOR
    else:
        crs_text = crs.to_string()
    return np.ascontiguousarray(pixels.transpose(1, 2, 0)), transform, crs_text


def resize_bilinear(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """`(H, W, C)` float32 -> `(height, width, C)`, as `F.interpolate(mode="bilinear", align_corners=False)`."""
    src_h, src_w = image.shape[:2]
    if (src_h, src_w) == (height, width):
        return image
    src_y = np.clip((np.arange(height, dtype=np.float32) + 0.5) * (src_h / height) - 0.5, 0.0, src_h - 1)
    src_x = np.clip((np.arange(width, dtype=np.float32) + 0.5) * (src_w / width) - 0.5, 0.0, src_w - 1)
    y0, x0 = np.floor(src_y).astype(np.int64), np.floor(src_x).astype(np.int64)
    y1, x1 = np.minimum(y0 + 1, src_h - 1), np.minimum(x0 + 1, src_w - 1)
    dy, dx = (src_y - y0)[:, None, None], (src_x - x0)[None, :, None]
    rows0 = (1 - dx) * image[y0][:, x0] + dx * image[y0][:, x1]
    rows1 = (1 - dx) * image[y1][:, x0] + dx * image[y1][:, x1]
    return ((1 - dy) * rows0 + dy * rows1).astype(np.float32)


def preprocess_array(rgb: np.ndarray) -> np.ndarray:
    """`(H, W, 3)` uint8 -> `(1, 3, 384, 384)` float32, ImageNet-normalised."""
    scaled = resize_bilinear(rgb.astype(np.float32) / 255.0, INPUT_SIZE, INPUT_SIZE)
    normalised = (scaled - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(normalised.transpose(2, 0, 1)[None], dtype=np.float32)


def preprocess(image_path: Any, params: dict[str, Any] | None = None) -> np.ndarray:
    """Chip path -> model input batch `(1, 3, 384, 384)` float32 (`mlm:input[].pre_processing_function`)."""
    rgb, _, _ = read_chip(image_path)
    return preprocess_array(rgb)


def decode(dets: np.ndarray, logits: np.ndarray, threshold: float, max_detections: int) -> np.ndarray:
    """Raw outputs of one chip -> `(N, 5)` rows `x1, y1, x2, y2, score` in normalised chip coordinates.

    Sigmoid over every query/class logit, the `max_detections` best query/class pairs, then only the solar-panel
    class with a score strictly above `threshold`, boxes clipped to the chip. Rows are sorted by descending score.
    """
    dets = np.asarray(dets, dtype=np.float32).reshape(-1, 4)
    logits = np.asarray(logits, dtype=np.float32).reshape(dets.shape[0], -1)
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -88.0, 88.0)))
    flat = scores.reshape(-1)
    k = min(max_detections, flat.size)
    top = np.argsort(-flat, kind="stable")[:k]
    classes, queries = top % scores.shape[1], top // scores.shape[1]
    keep = (classes == CLASS_INDEX) & (flat[top] > threshold)
    queries, kept_scores = queries[keep], flat[top][keep]
    cx, cy, w, h = dets[queries].T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return np.column_stack([np.clip(boxes, 0.0, 1.0), kept_scores]).astype(np.float32)


def postprocess(raw_output: Any, params: dict[str, Any] | None = None) -> np.ndarray:
    """ONNX outputs `(dets, labels)` of one chip -> decoded `(N, 5)` boxes (`mlm:output[].post_processing_function`)."""
    dets, logits = raw_output
    cfg = parse_inference_params(params)
    return decode(dets, logits, cfg.confidence_threshold, cfg.max_detections)


def run_session(session: Any, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One forward pass; outputs matched by name so the order in the graph does not matter."""
    outputs = session.run(None, {session.get_inputs()[0].name: batch})
    names = [output.name for output in session.get_outputs()]
    dets = outputs[names.index(DETS_OUTPUT)] if DETS_OUTPUT in names else outputs[0]
    logits = outputs[names.index(LOGITS_OUTPUT)] if LOGITS_OUTPUT in names else outputs[1]
    return np.asarray(dets), np.asarray(logits)


def box_ring_wgs84(box: np.ndarray, width: int, height: int, transform: Affine, crs: str) -> list[list[float]]:
    """Normalised `x1, y1, x2, y2` of a chip -> closed polygon ring `[[lon, lat], ...]` in EPSG:4326."""
    x1, y1, x2, y2 = box[0] * width, box[1] * height, box[2] * width, box[3] * height
    cols = [x1, x2, x2, x1, x1]
    rows = [y1, y1, y2, y2, y1]
    xs, ys = zip(*(transform * (col, row) for col, row in zip(cols, rows, strict=True)), strict=True)
    if crs.upper() != WGS84:
        xs, ys = rasterio.warp.transform(crs, WGS84, list(xs), list(ys))
    return [[round(float(x), 7), round(float(y), 7)] for x, y in zip(xs, ys, strict=True)]


def predict_chip(session: Any, path: Path, cfg: InferenceParams) -> list[dict[str, Any]]:
    """One chip through the session: its detections as GeoJSON features."""
    rgb, transform, crs = read_chip(path)
    height, width = rgb.shape[:2]
    dets, logits = run_session(session, preprocess_array(rgb))
    rows = decode(dets[0], logits[0], cfg.confidence_threshold, cfg.max_detections)
    return [
        {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [box_ring_wgs84(row[:4], width, height, transform, crs)]},
            "properties": {"class": CLASS_VALUE, "confidence": round(float(row[4]), 4)},
        }
        for row in rows
    ]


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Directory of chips -> FeatureCollection of solar-panel boxes as EPSG:4326 polygons with `class`, `confidence`."""
    cfg = parse_inference_params(params)
    chips = chip_paths(resolve_directory(input_images[IMAGE_INPUT], "*.tif*"))
    if not chips:
        raise FileNotFoundError(f"no chips found in {input_images[IMAGE_INPUT]}")
    features: list[dict[str, Any]] = []
    for path in chips:
        features.extend(predict_chip(session, path, cfg))
    log.info("predict: %d chips, %d detections above %.3f", len(chips), len(features), cfg.confidence_threshold)
    return {"type": "FeatureCollection", "features": features}
