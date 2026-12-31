"""Prediction for the RF-DETR Base boat detector. Serving imports this module, so it imports nothing from ZenML.

Touching 256 px tiles are joined into one mosaic, resampled to the 0.149 m training resolution and cut into 512 px
windows that overlap by 128 px. Each window runs through the exported ONNX graph; boxes that pass the confidence
threshold are merged across windows with numpy non-maximum suppression and georeferenced to WGS84 polygons.
"""

import re
from pathlib import Path
from typing import Any

from fair.stac.inputs import IMAGE_INPUT

MODEL_GSD = 0.14929107086948487  # meters per pixel of the training chips, a zoom 20 tile pixel at the equator
WINDOW_SIZE = 512  # training chip size; neighbouring tiles are joined, never upscaled, to reach it
WINDOW_OVERLAP = 128
MODEL_INPUT_SIZE = 560  # the ONNX graph takes a fixed (1, 3, 560, 560) input
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
TOP_K = 300  # (query, class) pairs kept per window, as RF-DETR's own post-processing does
NMS_IOU = 0.5  # boxes from overlapping windows that overlap more than this are one boat
PAD_VALUE = 114  # grey fill for missing tiles and for images smaller than a window, as in the training chips
CLASS_VALUE = 1  # `classification:classes` value of boat in stac-item.json
CHIP_SUFFIXES = (".tif", ".tiff")
_TILE_NAME = re.compile(r"^OAM-(\d+)-(\d+)-(\d+)\.tiff?$")


def chip_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in CHIP_SUFFIXES)


def read_rgb(src: Any) -> Any:
    """First three bands of an open 8-bit raster -> `(height, width, 3)` uint8 array."""
    import numpy as np

    rgb = src.read([1, 2, 3])
    if rgb.dtype != np.uint8:
        raise ValueError(f"{src.name} is {rgb.dtype}; expected 8-bit RGB (uint8)")
    return np.ascontiguousarray(rgb.transpose(1, 2, 0))


def _resize_bilinear(chw: Any, height: int, width: int) -> Any:
    """Bilinear resize with half-pixel centres and edge clamping, without antialiasing (torch `align_corners=False`)."""
    import numpy as np

    h, w = chw.shape[1:]
    ys = np.clip((np.arange(height) + 0.5) * h / height - 0.5, 0, h - 1)
    xs = np.clip((np.arange(width) + 0.5) * w / width - 0.5, 0, w - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (ys - y0)[None, :, None], (xs - x0)[None, None, :]
    top = chw[:, y0][:, :, x0] * (1 - wx) + chw[:, y0][:, :, x1] * wx
    bottom = chw[:, y1][:, :, x0] * (1 - wx) + chw[:, y1][:, :, x1] * wx
    return (top * (1 - wy) + bottom * wy).astype(np.float32)


def preprocess(image: Any) -> Any:
    """One window, an `(H, W, 3)` uint8 array or a path to an RGB GeoTIFF -> normalised float32 `(1, 3, 560, 560)`."""
    import numpy as np

    if not isinstance(image, np.ndarray):
        import rasterio

        with rasterio.open(image) as src:
            image = read_rgb(src)
    chw = _resize_bilinear(image.transpose(2, 0, 1).astype(np.float32) / 255.0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    mean = np.asarray(MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(STD, dtype=np.float32)[:, None, None]
    return ((chw - mean) / std)[np.newaxis]


def postprocess(raw_output: Any, width: int = WINDOW_SIZE, height: int = WINDOW_SIZE) -> tuple[Any, Any]:
    """ONNX `dets` `(1, Q, 4)` and `labels` `(1, Q, C)` of one window -> boxes `(K, 4)` as x0, y0, x1, y1 in window
    pixels and their scores `(K,)`, for the top 300 (query, class) pairs by sigmoid score; every class is a boat."""
    import numpy as np

    dets, logits = (np.asarray(output) for output in raw_output)
    probabilities = 1 / (1 + np.exp(-logits[0]))
    flat = probabilities.reshape(-1)
    top = np.argsort(-flat)[:TOP_K]
    queries, scores = top // probabilities.shape[1], flat[top]
    cx, cy, w, h = dets[0][queries].T
    w, h = np.clip(w, 0, None), np.clip(h, 0, None)
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) * np.array(
        [width, height, width, height], np.float32
    )
    return boxes.astype(np.float32), scores.astype(np.float32)


def nms(boxes: Any, scores: Any, iou_threshold: float = NMS_IOU) -> list[int]:
    """Indices of the boxes kept by greedy non-maximum suppression, highest score first."""
    import numpy as np

    keep: list[int] = []
    order = np.argsort(-scores)
    while len(order):
        best = int(order[0])
        keep.append(best)
        rest = order[1:]
        if not len(rest):
            break
        x0 = np.maximum(boxes[best, 0], boxes[rest, 0])
        y0 = np.maximum(boxes[best, 1], boxes[rest, 1])
        x1 = np.minimum(boxes[best, 2], boxes[rest, 2])
        y1 = np.minimum(boxes[best, 3], boxes[rest, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        area = (boxes[best, 2] - boxes[best, 0]) * (boxes[best, 3] - boxes[best, 1])
        areas = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        order = rest[inter / np.maximum(area + areas - inter, 1e-9) <= iou_threshold]
    return keep


def windows(height: int, width: int, size: int = WINDOW_SIZE, overlap: int = WINDOW_OVERLAP) -> list[tuple[int, int]]:
    """Top-left `(row, column)` of each window; the last row and column of windows end at the image edge."""
    step = size - overlap
    rows = list(range(0, max(1, height - size) + 1, step)) or [0]
    columns = list(range(0, max(1, width - size) + 1, step)) or [0]
    if rows[-1] + size < height:
        rows.append(height - size)
    if columns[-1] + size < width:
        columns.append(width - size)
    return [(max(0, row), max(0, column)) for row in rows for column in columns]


def _touching(keys: set[tuple[int, int, int]]) -> list[list[tuple[int, int, int]]]:
    """Groups of tiles of one zoom that touch at an edge or a corner."""
    left, groups = set(keys), []
    while left:
        stack, group = [left.pop()], []
        while stack:
            x, y, z = stack.pop()
            group.append((x, y, z))
            for neighbour in [(x + dx, y + dy, z) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]:
                if neighbour in left:
                    left.remove(neighbour)
                    stack.append(neighbour)
        groups.append(sorted(group))
    return sorted(groups)


def _mosaic(tiles: dict[tuple[int, int, int], Path]) -> tuple[Any, Any, Any]:
    """Join OAM-x-y-z tiles into one RGB array placed by tile index, in EPSG:3857; missing tiles are grey."""
    import mercantile
    import numpy as np
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import Affine

    x0, y0 = min(x for x, _, _ in tiles), min(y for _, y, _ in tiles)
    columns, rows = max(x for x, _, _ in tiles) - x0 + 1, max(y for _, y, _ in tiles) - y0 + 1
    zoom = next(iter(tiles))[2]
    mosaic, size = None, 0
    for (x, y, _), path in sorted(tiles.items()):
        with rasterio.open(path) as src:
            rgb = read_rgb(src)
        if mosaic is None:
            size = rgb.shape[0]
            mosaic = np.full((rows * size, columns * size, 3), PAD_VALUE, dtype=np.uint8)
        if rgb.shape[:2] != (size, size):
            raise ValueError(f"{path.name} is {rgb.shape[1]}x{rgb.shape[0]} px; every tile must be {size}x{size}")
        mosaic[(y - y0) * size : (y - y0 + 1) * size, (x - x0) * size : (x - x0 + 1) * size] = rgb
    west, _, east, north = mercantile.xy_bounds(x0, y0, zoom)
    resolution = (east - west) / size
    return mosaic, Affine(resolution, 0.0, west, 0.0, -resolution, north), CRS.from_epsg(3857)


def _rasters(paths: list[Path]) -> list[tuple[Any, Any, Any]]:
    """`(rgb, transform, crs)` for each group of touching OAM-x-y-z tiles, and for every other GeoTIFF on its own."""
    import rasterio

    tiles = {
        (int(match[1]), int(match[2]), int(match[3])): path for path in paths if (match := _TILE_NAME.match(path.name))
    }
    rasters = [_mosaic({key: tiles[key] for key in group}) for group in _touching(set(tiles))]
    for path in paths:
        if _TILE_NAME.match(path.name):
            continue
        with rasterio.open(path) as src:
            if src.crs is None or src.crs.is_geographic:
                raise ValueError(f"{path.name} needs a projected CRS in meters, got {src.crs}")
            rasters.append((read_rgb(src), src.transform, src.crs))
    return rasters


def _resample(rgb: Any, transform: Any, crs: Any) -> tuple[Any, Any]:
    """Resample to MODEL_GSD in CRS units: average when shrinking, bilinear when enlarging."""
    from rasterio.enums import Resampling
    from rasterio.io import MemoryFile
    from rasterio.transform import Affine

    factor = MODEL_GSD / abs(transform.a)
    height, width = rgb.shape[:2]
    out_height, out_width = max(1, round(height / factor)), max(1, round(width / factor))
    if (out_height, out_width) == (height, width):
        return rgb, transform
    profile = {"driver": "GTiff", "width": width, "height": height, "count": 3, "dtype": "uint8"}
    with MemoryFile() as memory:
        with memory.open(**profile, crs=crs, transform=transform) as dataset:
            dataset.write(rgb.transpose(2, 0, 1))
        with memory.open() as dataset:
            resampled = dataset.read(
                [1, 2, 3],
                out_shape=(3, out_height, out_width),
                resampling=Resampling.average if factor > 1 else Resampling.bilinear,
            )
    return resampled.transpose(1, 2, 0), transform * Affine.scale(width / out_width, height / out_height)


def detect(session: Any, rgb: Any, confidence_threshold: float) -> tuple[Any, Any]:
    """Boxes `(N, 4)` in image pixels and scores `(N,)` over every window of an RGB image, after NMS."""
    import numpy as np

    height, width = rgb.shape[:2]
    pad_rows, pad_columns = max(0, WINDOW_SIZE - height), max(0, WINDOW_SIZE - width)
    if pad_rows or pad_columns:
        rgb = np.pad(rgb, ((0, pad_rows), (0, pad_columns), (0, 0)), constant_values=PAD_VALUE)
    input_name = session.get_inputs()[0].name
    all_boxes, all_scores = [], []
    for row, column in windows(*rgb.shape[:2]):
        window = rgb[row : row + WINDOW_SIZE, column : column + WINDOW_SIZE]
        raw = session.run(["dets", "labels"], {input_name: preprocess(window)})
        boxes, scores = postprocess(raw, window.shape[1], window.shape[0])
        kept = scores >= confidence_threshold
        all_boxes.append(boxes[kept] + [column, row, column, row])
        all_scores.append(scores[kept])
    boxes, scores = np.concatenate(all_boxes), np.concatenate(all_scores)
    keep = nms(boxes, scores)
    return boxes[keep], scores[keep]


def _features(boxes: Any, scores: Any, transform: Any, crs: Any) -> list[dict[str, Any]]:
    from rasterio.warp import transform as reproject_points

    if not len(boxes):
        return []
    # Bottom-left, bottom-right, top-right, top-left: a counterclockwise ring on a north-up image.
    corners = [corner for x0, y0, x1, y1 in boxes for corner in ((x0, y1), (x1, y1), (x1, y0), (x0, y0))]
    xs, ys = zip(*(transform * (float(px), float(py)) for px, py in corners), strict=True)
    lons, lats = reproject_points(crs, "EPSG:4326", list(xs), list(ys))
    features = []
    for index, score in enumerate(scores):
        ring = [[lons[i], lats[i]] for i in range(4 * index, 4 * index + 4)]
        features.append(
            {
                "type": "Feature",
                "properties": {"class": CLASS_VALUE, "confidence": round(float(score), 4)},
                "geometry": {"type": "Polygon", "coordinates": [[*ring, ring[0]]]},
            }
        )
    return features


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Detect boats in a folder of OAM-x-y-z tiles, or in GeoTIFFs in a projected CRS, as WGS84 box polygons."""
    from fair.utils.data import resolve_directory

    if "confidence_threshold" not in params:
        raise ValueError("predict requires a 'confidence_threshold' parameter")
    confidence_threshold = float(params["confidence_threshold"])
    paths = chip_paths(resolve_directory(input_images[IMAGE_INPUT]))
    if not paths:
        raise FileNotFoundError(f"No georeferenced (.tif/.tiff) chips found in {input_images[IMAGE_INPUT]}")

    features: list[dict[str, Any]] = []
    for rgb, transform, crs in _rasters(paths):
        resampled, resampled_transform = _resample(rgb, transform, crs)
        boxes, scores = detect(session, resampled, confidence_threshold)
        features.extend(_features(boxes, scores, resampled_transform, crs))
    return {"type": "FeatureCollection", "features": features}
