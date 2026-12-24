"""Torch-free roof model serving functions."""

import json
import tempfile
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import transform_bounds
from shapely.geometry import box

from fair.osm import chips_area, fetch_osm
from fair.utils.data import resolve_directory

from .data import IMAGENET_MEAN, IMAGENET_STD, parse_footprints, prepare_footprints
from .vectorize import mask_to_polygons, merge_across_chips

MODEL_NAME = "roof-material-segmentation"
INPUT_SIZE = 256
CLASS_VALUES = (0, 1, 2, 3, 4, 5)


def preprocess(image_path: str | Path) -> np.ndarray:
    """Read and normalise a 256-pixel RGB chip."""
    with rasterio.open(image_path) as src:
        if src.count != 3 or any(dtype != "uint8" for dtype in src.dtypes):
            raise ValueError("Image must have exactly 3 bands of uint8 RGB data")
        if src.crs is None:
            raise ValueError("Image must have a CRS")
        rgb = src.read([1, 2, 3], out_shape=(3, INPUT_SIZE, INPUT_SIZE)).astype(np.float32) / 255
    return ((rgb - IMAGENET_MEAN) / IMAGENET_STD)[None]


def postprocess(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return argmax classes and stable softmax probabilities."""
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs.argmax(axis=1).astype(np.uint8), probs


def check_model_metadata(session: Any) -> None:
    """Reject exports without roof-model provenance metadata."""
    metadata = session.get_modelmeta().custom_metadata_map
    missing = {"model_id", "class_set", "weight_provenance"} - metadata.keys()
    if missing:
        raise ValueError(f"Roof model metadata missing: {sorted(missing)}")


def _chip_paths(directory: Path) -> list[Path]:
    """The GeoTIFF chips, without sidecars such as .tif.aux.xml."""
    return sorted(p for p in directory.glob("*.tif*") if p.suffix.lower() in {".tif", ".tiff"})


def _osm_buildings(directory: Path) -> str:
    """OpenStreetMap buildings over the chips, as GeoJSON text."""
    bounds = []
    for path in _chip_paths(directory):
        with rasterio.open(path) as src:
            bounds.append(transform_bounds(src.crs, "EPSG:4326", *src.bounds))
    with tempfile.TemporaryDirectory() as work:
        target = Path(work) / "buildings.geojson"
        fetch_osm("raw-data", {"building": ["*"]}, "polygon", chips_area(bounds), target, timeout_s=120)
        return target.read_text()


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Predict chip by chip and join roofs across chips, inside supplied footprints or else OpenStreetMap ones."""
    check_model_metadata(session)
    chips = Path(resolve_directory(input_images["image"], "*.tif*"))
    source = (params.get("footprints_geojson_uri") or "").strip()
    if not source:
        text = _osm_buildings(chips)
        if not json.loads(text)["features"]:
            return {"type": "FeatureCollection", "features": []}
    elif source.startswith("{"):
        text = source
    elif source.startswith("https://"):
        with urlopen(source, timeout=30) as response:
            text = response.read().decode("utf-8")
    else:
        raise ValueError(f"footprints_geojson_uri must be an https:// URL or GeoJSON text, got {source!r}")
    footprints = prepare_footprints(parse_footprints(text))
    if footprints.empty:
        raise ValueError("Footprints must contain at least one polygon")
    features = []
    projected: dict[str, Any] = {}
    for path in _chip_paths(chips):
        image = preprocess(path)
        with rasterio.open(path) as src:
            left, bottom, right, top = src.bounds
            transform = from_bounds(left, bottom, right, top, INPUT_SIZE, INPUT_SIZE)
            crs = src.crs
            mask = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
            key = crs.to_string()
            if key not in projected:
                projected[key] = footprints.to_crs(crs)
            candidates = projected[key]
            local = candidates.iloc[candidates.sindex.query(box(*src.bounds), predicate="intersects")].copy()
            local.geometry = local.geometry.intersection(box(*src.bounds))
            local = local[~local.geometry.is_empty]
            if not local.empty:
                mask = rasterize(
                    [(g, 1) for g in local.geometry], out_shape=mask.shape, transform=transform, dtype="float32"
                )
        inputs = {
            "image": image,
            "footprint": mask[None, None],
            "has_footprint": np.ones(1, dtype=np.float32),
        }
        logits = session.run(["logits"], {i.name: inputs[i.name] for i in session.get_inputs()})[0]
        classes, probs = postprocess(logits)
        features.extend(mask_to_polygons(classes[0], probs[0], transform, crs, local))
    merged = merge_across_chips(
        features,
        footprints,
        float(params.get("min_area_m2", 0)),
        float(params.get("simplify_tolerance_m", 0)),
    )
    threshold = float(params.get("confidence_threshold", 0.5))
    return {"type": "FeatureCollection", "features": [f for f in merged if f["properties"]["confidence"] >= threshold]}
