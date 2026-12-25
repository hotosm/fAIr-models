"""Prediction for dinov3-damage. Serving imports this module, so it imports nothing from ZenML."""

import json
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fair.utils.data import resolve_directory

POST_INPUT = "post"
PRE_INPUT = "pre"
OUTPUT_VARIABLES = ["damage_class", "confidence", "osm_id"]
# Footprints that stood before the event, including those since mapped as damaged or destroyed.
OSM_FOOTPRINT_FAMILIES = [
    {"key": "building", "status": "standing"},
    {"key": "damaged:building", "status": "damaged"},
    {"key": "destroyed:building", "status": "destroyed"},
]


def dda_config() -> Any:
    from dda.config import load_config

    return load_config(None, ["radiometric_normalize=false"])


def buildings_geojson_uri(params: dict[str, Any]) -> str | None:
    """The `buildings_geojson_uri` parameter, or None when it is empty; raises ValueError unless it is https://."""
    uri = params.get("buildings_geojson_uri") or None
    if uri is not None:
        parsed = urlparse(uri)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"buildings_geojson_uri must be an https:// URL, got {uri!r}")
    return uri


def predict(
    session: Any, input_images: dict[str, str], params: dict[str, Any], buildings_path: Path | None = None
) -> dict[str, Any]:
    """Damage per building footprint over the area the post-event chips cover, compared with the pre-event
    chips when given; the footprints come from `buildings_path`, else `buildings_geojson_uri`, else OpenStreetMap."""
    from dda.onnx_infer import predict_damage_onnx
    from dda.pipeline.chip_windows import area_inputs
    from dda.pool import filter_by_confidence

    if POST_INPUT not in input_images:
        raise ValueError(f"imagery for input {POST_INPUT!r} is required")
    buildings_uri = buildings_geojson_uri(params)
    config = dda_config()
    config.osm_tag_families = OSM_FOOTPRINT_FAMILIES
    with tempfile.TemporaryDirectory() as work_dir:
        post_raster, pre_raster, buildings = area_inputs(
            resolve_directory(input_images[POST_INPUT], "*.tif*"),
            resolve_directory(input_images[PRE_INPUT], "*.tif*") if PRE_INPUT in input_images else None,
            str(buildings_path) if buildings_path is not None else buildings_uri,
            Path(work_dir),
            config,
        )
        scored = predict_damage_onnx(session, post_raster, pre_raster, buildings, config)
    kept = filter_by_confidence(scored, float(params["confidence_threshold"]))
    kept = kept.assign(confidence=kept["damage_confidence"].round(4))
    if "osm_id" not in kept.columns:
        kept = kept.assign(osm_id=None)
    return json.loads(kept[[*OUTPUT_VARIABLES, "geometry"]].to_crs("EPSG:4326").to_json(na="null"))


def preprocess(image_path: Any) -> Any:
    """One RGB chip as a normalised (1, 3, H, W) float32 input; post and pre chips take the same transform."""
    import numpy as np
    import rasterio
    from dda.config import DINOV3_MEAN, DINOV3_STD

    with rasterio.open(image_path) as src:
        rgb = src.read([1, 2, 3]).transpose(1, 2, 0)
    mean = np.asarray(DINOV3_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(DINOV3_STD, dtype=np.float32).reshape(3, 1, 1)
    return ((rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - mean) / std)[np.newaxis, ...]


def postprocess(damage_logits: Any) -> Any:
    """Per-pixel damage class (0 no damage to 3 destroyed) from the (N, 4, H, W) damage logits."""
    import numpy as np

    return np.asarray(damage_logits).argmax(axis=1).astype(np.uint8)
