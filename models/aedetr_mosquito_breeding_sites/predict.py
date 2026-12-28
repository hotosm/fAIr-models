"""Prediction for the mosquito breeding site model. Serving imports this module, so it imports nothing from ZenML."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import mercantile
import numpy as np
import rasterio
import shapely
from PIL import Image

from fair.stac.inputs import IMAGE_INPUT
from fair.stac.splits import chip_tile
from fair.utils.data import resolve_directory

CLASS_NAMES = ("tires", "waste", "water_tank")
RESOLUTION = 640
# From this zoom on, 2 x 2 chips are joined: about 19 m, close to the 15 m crops the base model was trained on.
JOIN_CHIPS_FROM_ZOOM = 22

Window = tuple[tuple[mercantile.Tile, ...], ...]  # rows of chips


def join_chips(chips: Iterable[mercantile.Tile], size: int) -> list[Window]:
    """Windows of size x size chips. With size 2, a second grid is shifted by one chip, so the windows overlap."""
    corners = {(x - (x - shift) % size, y - (y - shift) % size, zoom) for x, y, zoom in chips for shift in range(size)}
    steps = range(size)
    return [tuple(tuple(mercantile.Tile(x + i, y + j, z) for i in steps) for j in steps) for x, y, z in sorted(corners)]


def window_bounds(window: Window) -> tuple[float, float, float, float]:
    """West, south, east and north in degrees."""
    top_left, bottom_right = mercantile.bounds(window[0][0]), mercantile.bounds(window[-1][-1])
    return top_left.west, bottom_right.south, bottom_right.east, top_left.north


def read_window(window: Window, chips: dict[mercantile.Tile, Path]) -> Image.Image:
    """The window's chips as one image, with missing chips in black."""
    parts = {tile: rasterio.open(chips[tile]).read([1, 2, 3]) for row in window for tile in row if tile in chips}
    black = np.zeros_like(next(iter(parts.values())))
    return Image.fromarray(np.block([[parts.get(tile, black) for tile in row] for row in window]).transpose(1, 2, 0))


def preprocess(window: Window, chips: dict[mercantile.Tile, Path]) -> np.ndarray:
    image = read_window(window, chips).resize((RESOLUTION, RESOLUTION), Image.Resampling.BILINEAR)
    pixels = (np.asarray(image) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return pixels.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def postprocess(raw_output: Any, windows: list[Window], threshold: float) -> dict[str, Any]:
    """GeoJSON of the boxes above the threshold. Overlapping boxes of a class become one feature."""
    boxes, logits = map(np.concatenate, zip(*raw_output, strict=True))
    west, south, east, north = np.array([window_bounds(window) for window in windows]).T[..., np.newaxis]
    x, y, width, height = np.moveaxis(boxes, -1, 0)
    left, right = (west + (x + side * width).clip(0, 1) * (east - west) for side in (-0.5, 0.5))
    top, bottom = (north - (y + side * height).clip(0, 1) * (north - south) for side in (-0.5, 0.5))
    polygons, confidences = shapely.box(left, bottom, right, top), 1 / (1 + np.exp(-logits))

    features = []
    for class_id in range(len(CLASS_NAMES)):
        shown = confidences[..., class_id] >= threshold
        found, scores = polygons[shown], confidences[shown, class_id]
        for shape in shapely.get_parts(shapely.union_all(found)):
            confidence = round(float(scores[shapely.contains(shape, shapely.centroid(found))].max()), 4)
            properties = {"class": class_id, "confidence": confidence}
            features.append({"type": "Feature", "geometry": shapely.geometry.mapping(shape), "properties": properties})
    return {"type": "FeatureCollection", "features": features}


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    chips_dir = resolve_directory(input_images[IMAGE_INPUT], "OAM-*.tif")
    chips = {chip_tile(path.name): path for path in chips_dir.glob("OAM-*.tif")}
    windows = join_chips(chips, size=2 if min(chips).z >= JOIN_CHIPS_FROM_ZOOM else 1)
    raw_output = [session.run(["dets", "labels"], {"input": preprocess(window, chips)}) for window in windows]
    return postprocess(raw_output, windows, params["confidence_threshold"])
