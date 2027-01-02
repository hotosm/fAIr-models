"""Prediction for unet-drainage-channels. Serving imports this module, so it imports nothing from ZenML."""

import re
from pathlib import Path
from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

CHIP_SIZE = 256
ENCODER = "resnet34"
CLASS_NAMES = ["background", "drain"]
# Label value for pixels that count in neither the loss nor the pixel scores.
IGNORE = 255
# OpenStreetMap waterway values the model maps; a label with another waterway value is left out.
DRAIN_WATERWAYS = {"drain", "ditch"}
# A drain is drawn at its `width` tag, or at DEFAULT_WIDTH_M without one.
DEFAULT_WIDTH_M = 1.0
# Ignored on each side of every drain, so a line mapped a little off the channel does not teach the model
# that the channel is background.
MARGIN_M = 1.0
# Predictions this close to the no-data edge of the image are dropped.
EDGE_M = 2.0
# Predicted pieces smaller than this are dropped before lines are traced.
MIN_PIECE_M2 = 1.0
# Traced lines are simplified to within this distance.
SIMPLIFY_M = 0.3
# Distances at which predicted and labelled lines are compared.
TOLERANCES_M = (1, 2, 4)
# Training tries a label every SLIDE_STEP pixels, and each pixel of shift costs SLIDE_PRIOR, so a tie keeps
# the label where it was mapped.
SLIDE_STEP = 2
SLIDE_PRIOR = 0.002
# The mask is extended by this many pixels before thinning, so a line runs to the edge of its chip.
SKELETON_PAD = 32
# fAIr names each chip after its web map tile: OAM-<x>-<y>-<zoom>.tif.
OAM_TILE = re.compile(r"OAM-(\d+)-(\d+)-\d+")
WIDTH = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*m?\s*$")


def _chip_paths(chips_href: str) -> list[Path]:
    chips = resolve_directory(chips_href)
    return [chips] if chips.is_file() else sorted(chips.rglob("*.tif"))


def preprocess(image_path: Any) -> Any:
    """Read a 256 x 256 RGB chip as a (1, 3, 256, 256) float32 tensor scaled to 0 to 1.

    The ImageNet mean and standard deviation are applied inside the ONNX graph, so only the
    division by 255 happens here.
    """
    import numpy as np
    import rasterio

    with rasterio.open(image_path) as src:
        rgb = src.read([1, 2, 3]).astype(np.float32) / 255.0
    if rgb.shape[1:] != (CHIP_SIZE, CHIP_SIZE):
        msg = f"{image_path}: chip is {rgb.shape[2]}x{rgb.shape[1]}, the model takes {CHIP_SIZE}x{CHIP_SIZE}"
        raise ValueError(msg)
    return rgb[np.newaxis]


def _probability(logits: Any) -> Any:
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(logits, dtype=np.float64), -50.0, 50.0)))


def postprocess(logits: Any, threshold: float) -> Any:
    """Turn (1, H, W) drain logits, or a batch of them, into a uint8 mask that is 1 where the drain
    probability is above the threshold."""
    import numpy as np

    return (_probability(logits)[..., 0, :, :] > threshold).astype(np.uint8)


def _metres_per_pixel(src: Any) -> float:
    """Ground width of one pixel of an open chip, whatever its coordinate system."""
    from pyproj import Geod
    from rasterio.warp import transform_bounds

    west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    middle = (south + north) / 2
    return Geod(ellps="WGS84").inv(west, middle, east, middle)[2] / src.width


def _no_data(rgb: Any) -> Any:
    """Pixels outside the drone image: black in all three bands of a (3, H, W) chip scaled 0 to 255."""
    import numpy as np

    return np.asarray(rgb).max(axis=0) <= 3


def _edge(no_data: Any, gsd: float) -> Any:
    """Pixels outside the drone image or within EDGE_M of its edge."""
    from scipy import ndimage

    return ndimage.distance_transform_edt(~no_data) <= EDGE_M / gsd if no_data.any() else no_data


def _clean(mask: Any, no_data: Any, gsd: float) -> Any:
    """A drain mask without its pixels at the edge of the image and without pieces under MIN_PIECE_M2.

    A model can score well on line length by scattering dots near the labels; dropping tiny pieces before
    anything is traced or scored removes that way out.
    """
    import numpy as np
    from scipy import ndimage

    mask = np.asarray(mask, bool) & ~_edge(no_data, gsd)
    # Pixels that touch at a corner belong to the same piece.
    pieces, count = ndimage.label(mask, structure=np.ones((3, 3), bool))
    if not count:
        return mask
    keep = np.bincount(pieces.ravel()) >= MIN_PIECE_M2 / gsd**2
    keep[0] = False
    return keep[pieces]


def _centrelines(mask: Any, gsd: float, min_length_m: float) -> list[Any]:
    """Centrelines of a drain mask as shapely lines in pixel coordinates, one vertex per pixel centre.

    The mask is thinned to lines one pixel wide, neighbouring pixels are joined, and the joins are merged
    into one line between each pair of ends or junctions. A loose end shorter than `min_length_m` is a
    side branch of the thinning or a speck, and is dropped.
    """
    import numpy as np
    import shapely
    from skimage.morphology import skeletonize

    pad = SKELETON_PAD
    s = skeletonize(np.pad(np.asarray(mask, bool), pad, mode="edge"))[pad:-pad, pad:-pad]
    # Pixel pairs to join: right, down, and the two diagonals where no straight step already links the pair.
    joins = (
        (s[:, :-1] & s[:, 1:], (1, 0)),
        (s[:-1, :] & s[1:, :], (0, 1)),
        (s[:-1, :-1] & s[1:, 1:] & ~s[:-1, 1:] & ~s[1:, :-1], (1, 1)),
        (s[:-1, 1:] & s[1:, :-1] & ~s[:-1, :-1] & ~s[1:, 1:], (-1, 1)),
    )
    segments = []
    for linked, (dx, dy) in joins:
        rows, cols = np.nonzero(linked)
        start = np.stack([cols + (1.5 if dx < 0 else 0.5), rows + 0.5], axis=1)
        segments.append(np.stack([start, start + np.array([dx, dy])], axis=1))
    segments = np.concatenate(segments)
    if not len(segments):
        return []

    def merged(parts: Any) -> list[Any]:
        return list(shapely.get_parts(shapely.line_merge(shapely.multilinestrings(parts))))

    lines = merged(shapely.linestrings(segments))
    for _ in range(3):
        ends: dict[tuple[float, ...], int] = {}
        for line in lines:
            for end in (line.coords[0], line.coords[-1]):
                ends[end] = ends.get(end, 0) + 1
        kept = [
            line
            for line in lines
            if line.length * gsd >= min_length_m or (ends[line.coords[0]] > 1 and ends[line.coords[-1]] > 1)
        ]
        if len(kept) == len(lines):
            break
        lines = merged(kept) if kept else []
    return lines


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import rasterio
    from pyproj import Transformer

    threshold = float(params.get("confidence_threshold", 0.3))
    min_length_m = float(params.get("min_length_m", 2.0))
    input_name = session.get_inputs()[0].name
    chip_paths = _chip_paths(input_images[IMAGE_INPUT])
    if not chip_paths:
        msg = f"No georeferenced (.tif) chips found in {input_images[IMAGE_INPUT]}"
        raise FileNotFoundError(msg)

    features: list[dict[str, Any]] = []
    for chip_path in chip_paths:
        with rasterio.open(chip_path) as src:
            transform, gsd = src.transform, _metres_per_pixel(src)
            to_wgs84 = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
        image = preprocess(chip_path)
        logits = session.run(None, {input_name: image})[0][0]
        probability = _probability(logits)[0]
        mask = _clean(postprocess(logits, threshold), _no_data(image[0] * 255.0), gsd)
        for line in _centrelines(mask, gsd, min_length_m):
            cols, rows = np.asarray(line.coords).astype(int).T
            x, y = transform * np.asarray(line.simplify(SIMPLIFY_M / gsd).coords).T
            lon, lat = to_wgs84.transform(x, y)
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "class": 1,
                        "confidence": round(float(probability[rows, cols].mean()), 3),
                    },
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[float(a), float(b)] for a, b in zip(lon, lat, strict=True)],
                    },
                }
            )
    return {"type": "FeatureCollection", "features": features}
