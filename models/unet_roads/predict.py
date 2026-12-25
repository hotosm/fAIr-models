"""Prediction for unet-roads. Serving imports this module, so it imports nothing from ZenML, MLflow or the fAIr client.

The chips of a request are placed on one Web Mercator pixel grid and the U-Net runs over that mosaic in overlapping
256 px windows blended with a Hann weight, so every pixel is predicted with imagery on all sides of it and a road is
one surface across chip edges. The road mask is closed and opened, small holes and small pieces are removed, and the
mask is vectorised once into polygons, which are simplified and carry the mean road probability over their pixels as
confidence.
"""

from pathlib import Path
from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

MODEL_INPUT_SIZE = 256
WINDOW_STRIDE = 128  # px between the overlapping model windows over the mosaic
DEFAULT_INFERENCE_PARAMS: dict[str, Any] = {
    "confidence_threshold": 0.5,
    "min_area_m2": 150.0,
    "simplify_m": 1.0,
}
# Mask clean-up in ground metres, sized to the 6 m training road width rather than exposed as parameters: gaps
# narrower than 2 * CLOSE_M are bridged, spurs narrower than 2 * OPEN_M and holes smaller than HOLE_M2 are removed.
CLOSE_M = 1.5
OPEN_M = 0.6
HOLE_M2 = 40.0
WEB_MERCATOR = "EPSG:3857"
BLOCK = 2048  # px of the mosaic predicted at once, plus a margin of one window stride for context
# Larger mosaics are cleaned and vectorised in regions of this many pixels on a side, and the polygons are clipped
# to the region (memory guard; a road then continues across the region edge as two abutting polygons).
MAX_REGION_PIXELS = 12_288


def chip_paths(chips_href: str) -> list[Path]:
    """The GeoTIFF chips under a local or remote folder, sorted by name; a single file is returned as is."""
    chips = resolve_directory(chips_href, "*.tif*")
    return [chips] if chips.is_file() else sorted(chips.rglob("*.tif"))


def preprocess(image_path: Any) -> Any:
    """Read an RGB chip as a (1, 3, 256, 256) float32 tensor scaled to 0 to 1."""
    import numpy as np
    import rasterio

    with rasterio.open(image_path) as src:
        rgb = src.read([1, 2, 3], out_shape=(3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)).astype(np.float32) / 255.0
    return rgb[np.newaxis]


def _probability(logits: Any) -> Any:
    """Sigmoid of the (..., H, W) road logits as a float64 (H, W) array."""
    import numpy as np

    logits = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-logits.reshape(logits.shape[-2:])))


def postprocess(logits: Any, params: dict[str, Any] | None = None) -> Any:
    """Turn (1, H, W) road logits into a uint8 road mask at `confidence_threshold` (its default when missing)."""
    import numpy as np

    threshold = float((params or {}).get("confidence_threshold", DEFAULT_INFERENCE_PARAMS["confidence_threshold"]))
    return (_probability(logits) >= threshold).astype(np.uint8)


def _chip_grids(chips: list[Path]) -> list[dict[str, Any]]:
    """Place the chips on common Web Mercator pixel grids, MODEL_INPUT_SIZE pixels per chip.

    Tiles are square in Web Mercator at every latitude, while the pixel height of their EPSG:4326 GeoTIFFs changes
    from one tile row to the next. Placing them by their Web Mercator bounds puts a whole request on one grid, so a
    road is one polygon across chip edges in both directions. Chips of a different pixel size form their own grid.
    """
    import rasterio
    from rasterio.transform import Affine
    from rasterio.warp import transform_bounds

    placed = []
    for path in chips:
        with rasterio.open(path) as src:
            west, south, east, north = transform_bounds(src.crs, WEB_MERCATOR, *src.bounds, densify_pts=2)
        px = ((east - west) / MODEL_INPUT_SIZE, (north - south) / MODEL_INPUT_SIZE)
        placed.append({"path": path, "west": west, "north": north, "px": px})
    grids: list[dict[str, Any]] = []
    for chip in placed:
        for grid in grids:
            if all(abs(a - b) <= 1e-3 * b for a, b in zip(chip["px"], grid["px"], strict=True)):
                grid["chips"].append(chip)
                break
        else:
            grids.append({"px": chip["px"], "chips": [chip]})
    for grid in grids:
        px_x, px_y = grid["px"]
        left = min(c["west"] for c in grid["chips"])
        top = max(c["north"] for c in grid["chips"])
        for c in grid["chips"]:
            c["col"] = round((c["west"] - left) / px_x)
            c["row"] = round((top - c["north"]) / px_y)
        grid["width"] = max(c["col"] for c in grid["chips"]) + MODEL_INPUT_SIZE
        grid["height"] = max(c["row"] for c in grid["chips"]) + MODEL_INPUT_SIZE
        grid["transform"] = Affine(px_x, 0.0, left, 0.0, -px_y, top)
    return grids


def _window_weights(size: int) -> Any:
    """A 2-D Hann window: copies of it every size / 2 pixels sum to one, so the blend is flat away from the edges."""
    import numpy as np

    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(size) + 0.5) / size)
    return np.outer(w, w).astype(np.float32)


def _window_starts(extent: int) -> list[int]:
    """Window origins every WINDOW_STRIDE px that cover `extent` px, the last one flush with the end."""
    starts = list(range(0, max(extent - MODEL_INPUT_SIZE, 0) + 1, WINDOW_STRIDE))
    if starts[-1] + MODEL_INPUT_SIZE < extent:
        starts.append(extent - MODEL_INPUT_SIZE)
    return starts


def _read_block(grid: dict[str, Any], y0: int, y1: int, x0: int, x1: int) -> tuple[Any, Any]:
    """The RGB pixels of the chips inside a block of the mosaic, and which of its pixels a chip covers."""
    import numpy as np
    import rasterio

    rgb = np.zeros((3, y1 - y0, x1 - x0), dtype=np.uint8)
    covered = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    size = MODEL_INPUT_SIZE
    for chip in grid["chips"]:
        r, c = chip["row"], chip["col"]
        if r >= y1 or r + size <= y0 or c >= x1 or c + size <= x0:
            continue
        with rasterio.open(chip["path"]) as src:
            pixels = src.read([1, 2, 3], out_shape=(3, size, size))
        ry0, ry1, cx0, cx1 = max(r, y0), min(r + size, y1), max(c, x0), min(c + size, x1)
        rgb[:, ry0 - y0 : ry1 - y0, cx0 - x0 : cx1 - x0] = pixels[:, ry0 - r : ry1 - r, cx0 - c : cx1 - c]
        covered[ry0 - y0 : ry1 - y0, cx0 - x0 : cx1 - x0] = True
    return rgb, covered


def _predict_region(session: Any, grid: dict[str, Any], y0: int, y1: int, x0: int, x1: int) -> Any:
    """Road probability (uint8, 0 to 255) of a region of the mosaic, from overlapping Hann-blended windows."""
    import numpy as np

    input_name = session.get_inputs()[0].name
    size, margin = MODEL_INPUT_SIZE, WINDOW_STRIDE
    weights = _window_weights(size)
    probability = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    for by in range(y0, y1, BLOCK):
        for bx in range(x0, x1, BLOCK):
            # Predict the block with a margin of context, so its edge pixels also sit inside some window.
            ry0, rx0 = max(by - margin, 0), max(bx - margin, 0)
            ry1, rx1 = min(by + BLOCK + margin, grid["height"]), min(bx + BLOCK + margin, grid["width"])
            rgb, covered = _read_block(grid, ry0, ry1, rx0, rx1)
            if not covered.any():
                continue
            pad_y, pad_x = max(size - rgb.shape[1], 0), max(size - rgb.shape[2], 0)
            if pad_y or pad_x:
                rgb = np.pad(rgb, ((0, 0), (0, pad_y), (0, pad_x)))
                covered = np.pad(covered, ((0, pad_y), (0, pad_x)))
            total = np.zeros(covered.shape, dtype=np.float32)
            weight = np.zeros(covered.shape, dtype=np.float32)
            scaled = rgb.astype(np.float32) / 255.0
            for wy in _window_starts(covered.shape[0]):
                for wx in _window_starts(covered.shape[1]):
                    if not covered[wy : wy + size, wx : wx + size].any():
                        continue
                    logits = session.run(None, {input_name: scaled[np.newaxis, :, wy : wy + size, wx : wx + size]})[0]
                    total[wy : wy + size, wx : wx + size] += _probability(logits).astype(np.float32) * weights
                    weight[wy : wy + size, wx : wx + size] += weights
            blended = np.where(covered, total / np.maximum(weight, 1e-6), 0.0)
            cy1, cx1 = min(by + BLOCK, y1), min(bx + BLOCK, x1)
            probability[by - y0 : cy1 - y0, bx - x0 : cx1 - x0] = np.rint(
                255.0 * blended[by - ry0 : cy1 - ry0, bx - rx0 : cx1 - rx0]
            ).astype(np.uint8)
    return probability


def _clean_mask(mask: Any, pixel_m: float, min_area_m2: float) -> Any:
    """Bridge small gaps, drop thin spurs, fill small holes and remove the pieces under `min_area_m2` in a road mask."""
    import numpy as np
    from skimage.morphology import binary_closing, binary_opening, disk, remove_small_holes, remove_small_objects

    close_px, open_px = round(CLOSE_M / pixel_m), round(OPEN_M / pixel_m)
    pad = max(close_px, open_px, 1)
    # Pad so a road that touches the mosaic edge is not eroded there by the opening or the closing.
    cleaned = np.pad(mask.astype(bool), pad, mode="edge")
    if close_px >= 1:
        cleaned = binary_closing(cleaned, disk(close_px))
    if open_px >= 1:
        cleaned = binary_opening(cleaned, disk(open_px))
    cleaned = cleaned[pad:-pad, pad:-pad]
    cleaned = remove_small_holes(cleaned, area_threshold=max(int(HOLE_M2 / pixel_m**2), 1))
    return remove_small_objects(cleaned, min_size=max(int(min_area_m2 / pixel_m**2), 1), connectivity=2)


def _polygon_features(
    probability: Any, transform: Any, params: dict[str, Any], clip: tuple[float, float, float, float] | None = None
) -> list[dict[str, Any]]:
    """Threshold a Web Mercator probability raster, clean the road mask and vectorise it into WGS84 polygons."""
    import math

    import numpy as np
    from pyproj import Geod, Transformer
    from rasterio.features import shapes
    from scipy import ndimage
    from shapely.geometry import box, mapping, shape
    from shapely.ops import transform as shapely_transform

    to_wgs84 = Transformer.from_crs(WEB_MERCATOR, "EPSG:4326", always_xy=True)
    geod = Geod(ellps="WGS84")
    # Web Mercator metres shrink by cos(latitude) on the ground.
    centre_lat = to_wgs84.transform(transform.c, transform.f + transform.e * probability.shape[0] / 2)[1]
    ground = math.cos(math.radians(centre_lat))
    pixel_m = abs(transform.a) * ground
    road = probability >= 255.0 * float(params["confidence_threshold"])
    mask = _clean_mask(road, pixel_m, float(params["min_area_m2"]))
    if not mask.any():
        return []
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    confidence = ndimage.mean(probability, labels, index=np.arange(1, count + 1)) / 255.0
    tolerance = float(params["simplify_m"]) / ground
    frame = box(*clip) if clip else None
    features = []
    for geometry, value in shapes(labels.astype(np.int32), mask=mask, connectivity=8, transform=transform):
        polygon = shape(geometry).simplify(tolerance, preserve_topology=True)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if frame is not None:
            polygon = polygon.intersection(frame)
        parts = [p for p in getattr(polygon, "geoms", [polygon]) if p.geom_type == "Polygon" and not p.is_empty]
        for part in parts:
            geo_polygon = shapely_transform(lambda x, y, _z=None, t=to_wgs84: t.transform(x, y), part)
            if abs(geod.geometry_area_perimeter(geo_polygon)[0]) < float(params["min_area_m2"]):
                continue
            features.append(
                {
                    "type": "Feature",
                    "properties": {"class": 1, "confidence": round(float(confidence[int(value) - 1]), 4)},
                    "geometry": mapping(geo_polygon),
                }
            )
    return features


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Run ONNX inference on the chips of `input_images["image"]` and return a GeoJSON FeatureCollection of road
    polygons, each with `class` 1 and a `confidence` in [0, 1].

    `params` may carry `confidence_threshold`, `min_area_m2` and `simplify_m`; missing ones take the defaults.
    """
    from rasterio.transform import Affine

    params = {**DEFAULT_INFERENCE_PARAMS, **(params or {})}
    chips = chip_paths(input_images[IMAGE_INPUT])
    if not chips:
        msg = f"No georeferenced (.tif) chips found in {input_images[IMAGE_INPUT]}"
        raise FileNotFoundError(msg)

    features: list[dict[str, Any]] = []
    for grid in _chip_grids(chips):
        height, width, transform = grid["height"], grid["width"], grid["transform"]
        whole = height <= MAX_REGION_PIXELS and width <= MAX_REGION_PIXELS
        for y0 in range(0, height, MAX_REGION_PIXELS):
            for x0 in range(0, width, MAX_REGION_PIXELS):
                y1, x1 = min(y0 + MAX_REGION_PIXELS, height), min(x0 + MAX_REGION_PIXELS, width)
                # A margin lets the clean-up see across the region edge; the polygons are clipped back to the region.
                margin = 0 if whole else round(CLOSE_M / abs(transform.a)) * 4 + WINDOW_STRIDE
                my0, mx0 = max(y0 - margin, 0), max(x0 - margin, 0)
                my1, mx1 = min(y1 + margin, height), min(x1 + margin, width)
                probability = _predict_region(session, grid, my0, my1, mx0, mx1)
                origin = transform * (mx0, my0)
                region_transform = Affine(transform.a, 0.0, origin[0], 0.0, transform.e, origin[1])
                clip = None
                if not whole:
                    west, north = transform * (x0, y0)
                    east, south = transform * (x1, y1)
                    clip = (west, south, east, north)
                features.extend(_polygon_features(probability, region_transform, params, clip))
    return {"type": "FeatureCollection", "features": features}
