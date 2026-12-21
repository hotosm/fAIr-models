"""Prediction for unet-roads. Serving imports this module, so it imports nothing from ZenML, MLflow or the fAIr client.

Every chip of a request goes through the ONNX U-Net; the road probabilities of chips that share a grid are pasted
into one mosaic, thresholded and vectorised, so a road comes out as one polygon across chip edges. The polygons are
simplified, filtered by geodesic area and each carries the mean road probability over its pixels as confidence.
"""

from pathlib import Path
from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

MODEL_INPUT_SIZE = 256
DEFAULT_INFERENCE_PARAMS: dict[str, Any] = {
    "confidence_threshold": 0.5,
    "min_area_m2": 30.0,
    "simplify_m": 0.5,
}
# Probability mosaics above this many pixels are vectorised chip by chip instead (memory guard).
MAX_MOSAIC_PIXELS = 150_000_000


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


def _mosaic_groups(chips: list[Path]) -> list[dict[str, Any]]:
    """Group chips that share a CRS and pixel size, and place each on a common pixel grid.

    Tiles downloaded for one request are aligned, so a group's probability maps can be
    pasted into one mosaic and vectorised together; a road then comes out as one polygon
    across chip edges instead of being cut at every tile boundary.
    """
    import rasterio
    from rasterio.transform import Affine

    groups: dict[tuple[str, float, float], dict[str, Any]] = {}
    for chip_path in chips:
        with rasterio.open(chip_path) as src:
            t = src.transform
            key = (str(src.crs), round(t.a, 12), round(t.e, 12))
            group = groups.setdefault(key, {"crs": src.crs, "res": (t.a, t.e), "chips": []})
            group["chips"].append(
                {"path": chip_path, "left": t.c, "top": t.f, "width": src.width, "height": src.height}
            )
    for group in groups.values():
        a, e = group["res"]
        left = min(c["left"] for c in group["chips"])
        top = max(c["top"] for c in group["chips"])
        for c in group["chips"]:
            c["col"] = round((c["left"] - left) / a)
            c["row"] = round((c["top"] - top) / e)
        group["width"] = max(c["col"] + c["width"] for c in group["chips"])
        group["height"] = max(c["row"] + c["height"] for c in group["chips"])
        group["transform"] = Affine(a, 0.0, left, 0.0, e, top)
    return list(groups.values())


def _polygon_features(probability: Any, transform: Any, crs: Any, params: dict[str, Any]) -> list[dict[str, Any]]:
    """Threshold one probability raster and vectorise the road mask into WGS84 polygon features."""
    import numpy as np
    from pyproj import Geod, Transformer
    from rasterio.features import geometry_mask, shapes
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as shapely_transform

    probability = np.asarray(probability, dtype=np.float32)
    mask = (probability >= float(params["confidence_threshold"])).astype(np.uint8)
    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    geod = Geod(ellps="WGS84")
    width = mask.shape[1]
    (lon0, lon1), (lat0, lat1) = to_wgs84.transform([transform.c, transform.c + transform.a * width], [transform.f] * 2)
    pixel_m = geod.inv(lon0, lat0, lon1, lat1)[2] / width
    # Simplify in raster CRS units so the tolerance means the same on EPSG:4326 and EPSG:3857 chips.
    tolerance = float(params["simplify_m"]) / pixel_m * abs(transform.a)
    features = []
    for geometry, _ in shapes(mask, mask=mask.astype(bool), transform=transform):
        # Confidence is the mean road probability over the raw (unsimplified) polygon.
        inside = geometry_mask([geometry], out_shape=mask.shape, transform=transform, invert=True)
        confidence = round(float(probability[inside].mean()), 4) if inside.any() else 0.0
        polygon = shape(geometry).simplify(tolerance, preserve_topology=True)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.is_empty:
            continue
        geo_polygon = shapely_transform(lambda x, y, _z=None, t=to_wgs84: t.transform(x, y), polygon)
        if abs(geod.geometry_area_perimeter(geo_polygon)[0]) < float(params["min_area_m2"]):
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {"class": 1, "confidence": confidence},
                "geometry": mapping(geo_polygon),
            }
        )
    return features


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Run ONNX inference on the chips of `input_images["image"]` and return a GeoJSON FeatureCollection of road
    polygons, each with `class` 1 and a `confidence` in [0, 1].

    `params` may carry `confidence_threshold`, `min_area_m2` and `simplify_m`; missing ones take the defaults.
    """
    import numpy as np
    import rasterio
    from skimage.transform import resize

    params = {**DEFAULT_INFERENCE_PARAMS, **(params or {})}
    input_name = session.get_inputs()[0].name

    chips = chip_paths(input_images[IMAGE_INPUT])
    if not chips:
        msg = f"No georeferenced (.tif) chips found in {input_images[IMAGE_INPUT]}"
        raise FileNotFoundError(msg)

    def chip_probability(chip: dict[str, Any]) -> Any:
        probability = _probability(session.run(None, {input_name: preprocess(chip["path"])})[0])
        if probability.shape != (chip["height"], chip["width"]):
            probability = resize(probability, (chip["height"], chip["width"]), order=1, anti_aliasing=False)
        return probability.astype(np.float32)

    features: list[dict[str, Any]] = []
    for group in _mosaic_groups(chips):
        if group["width"] * group["height"] <= MAX_MOSAIC_PIXELS:
            mosaic = np.zeros((group["height"], group["width"]), dtype=np.float32)
            for chip in group["chips"]:
                r, c = chip["row"], chip["col"]
                mosaic[r : r + chip["height"], c : c + chip["width"]] = chip_probability(chip)
            features.extend(_polygon_features(mosaic, group["transform"], group["crs"], params))
        else:
            for chip in group["chips"]:
                with rasterio.open(chip["path"]) as src:
                    features.extend(_polygon_features(chip_probability(chip), src.transform, src.crs, params))
    return {"type": "FeatureCollection", "features": features}
