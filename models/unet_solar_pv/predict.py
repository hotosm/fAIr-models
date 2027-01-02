"""Prediction for unet-solar-pv. Serving imports this module, so it imports nothing from ZenML."""

import re
from pathlib import Path
from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

CHIP_SIZE = 256
ENCODER = "resnet34"
# fAIr names each chip after its web map tile: OAM-<x>-<y>-<zoom>.tif.
OAM_TILE = re.compile(r"OAM-(\d+)-(\d+)-\d+")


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


def _panel_probability(logits: Any) -> Any:
    """The panel probability of every pixel of a (1, H, W) logit map: the sigmoid of its one channel."""
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(logits, dtype=np.float64)[0], -50.0, 50.0)))


def postprocess(logits: Any, threshold: float) -> Any:
    """Turn a (1, H, W) solar panel logit map into a uint8 panel mask."""
    import numpy as np

    return (_panel_probability(logits) >= threshold).astype(np.uint8)


def _mean_per_polygon(values: Any, polygons: list[Any]) -> list[float]:
    """Mean of `values` over the pixels of each polygon, the polygons in pixel coordinates."""
    import numpy as np
    from rasterio.features import rasterize

    if not polygons:
        return []
    ids = rasterize([(polygon, i) for i, polygon in enumerate(polygons, start=1)], out_shape=values.shape, fill=0)
    sums = np.bincount(ids.ravel(), weights=values.ravel(), minlength=len(polygons) + 1)
    counts = np.bincount(ids.ravel(), minlength=len(polygons) + 1)
    return [float(sums[i] / max(counts[i], 1)) for i in range(1, len(polygons) + 1)]


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    import rasterio
    from pyproj import Transformer
    from rasterio.features import shapes
    from shapely.affinity import affine_transform
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as shapely_transform

    threshold = float(params.get("confidence_threshold", 0.5))
    input_name = session.get_inputs()[0].name
    chip_paths = _chip_paths(input_images[IMAGE_INPUT])
    if not chip_paths:
        msg = f"No georeferenced (.tif) chips found in {input_images[IMAGE_INPUT]}"
        raise FileNotFoundError(msg)

    features: list[dict[str, Any]] = []
    for chip_path in chip_paths:
        with rasterio.open(chip_path) as src:
            transform = src.transform
            to_wgs84 = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
        logits = session.run(None, {input_name: preprocess(chip_path)})[0][0]
        mask = postprocess(logits, threshold)
        # Panels in pixel coordinates first, so each one's mean probability is read from its own pixels.
        pixels = [shape(geom) for geom, _ in shapes(mask, mask=mask.astype(bool))]
        to_crs = [transform.a, transform.b, transform.d, transform.e, transform.c, transform.f]
        for piece, confidence in zip(pixels, _mean_per_polygon(_panel_probability(logits), pixels), strict=True):
            polygon = shapely_transform(
                lambda x, y, _z=None, t=to_wgs84: t.transform(x, y), affine_transform(piece, to_crs)
            )
            features.append(
                {
                    "type": "Feature",
                    "properties": {"class": 1, "confidence": round(confidence, 3)},
                    "geometry": mapping(polygon),
                }
            )
    return {"type": "FeatureCollection", "features": features}
