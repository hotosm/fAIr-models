"""Prediction for dinov3-vits16-natural-water. Serving imports this module, so it imports nothing from ZenML, MLflow,
torch or the fAIr client."""

from pathlib import Path
from typing import Any

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory

DEFAULT_PARAMS: dict[str, Any] = {"confidence_threshold": 0.50, "min_area_px": 32}
SNAP_DEGREES = 1e-8


def _params(params: dict[str, Any] | None) -> dict[str, Any]:
    p = {**DEFAULT_PARAMS, **{k: v for k, v in (params or {}).items() if v is not None}}
    return {"confidence_threshold": float(p["confidence_threshold"]), "min_area_px": int(p["min_area_px"])}


def _read_chip(path: Path) -> Any:
    """The chip at `path`; an error when it isn't the model's input size."""
    from . import data

    chip = data.read(path)
    if chip.rgb.shape[:2] != (data.CHIP, data.CHIP):
        raise ValueError(f"{path.name}: expected {data.CHIP} x {data.CHIP} px, got {chip.rgb.shape[:2]}")
    return chip


def preprocess(image_path: Any) -> Any:
    """A chip -> the model's input: ImageNet-normalised float32 (1, 3, 256, 256)."""
    import numpy as np

    from . import data

    return data.normalise(_read_chip(Path(image_path)).rgb)[np.newaxis, ...]


def postprocess(raw_output: Any, params: dict[str, Any] | None = None) -> Any:
    """Water probabilities (B, 1, H, W), (1, H, W) or (H, W) -> uint8 water mask (H, W) or (B, H, W): 1 = water."""
    import numpy as np

    probs = np.asarray(raw_output, dtype=np.float32)
    if probs.ndim == 4:
        probs = probs[:, 0]
    if probs.ndim == 3 and probs.shape[0] == 1:
        probs = probs[0]
    return (probs >= _params(params)["confidence_threshold"]).astype(np.uint8)


def _polygons(probs: Any, chip: Any, settings: dict[str, Any]) -> list[tuple[Any, float]]:
    """(polygon in EPSG:4326, mean water probability) for each water region of one chip."""
    import numpy as np
    import shapely
    from rasterio.features import shapes
    from rasterio.warp import transform_geom
    from scipy import ndimage

    from . import data

    mask = postprocess(probs, settings).astype(bool) & data.valid_mask(chip.rgb)
    regions = data.regions(mask, settings["min_area_px"])
    ids = np.unique(regions[regions > 0])
    if not len(ids):
        return []
    mean_prob = dict(zip(ids.tolist(), ndimage.mean(probs, labels=regions, index=ids), strict=True))
    out = []
    for geometry, value in shapes(regions.astype(np.int32), mask=regions > 0, transform=chip.transform):
        lonlat = shapely.geometry.shape(transform_geom(chip.crs, data.WGS84, geometry))
        # Snap to ~1 mm so edges shared by neighbouring chips coincide exactly and merge without slivers.
        lonlat = shapely.make_valid(shapely.set_precision(lonlat, SNAP_DEGREES))
        out.append((lonlat, float(mean_prob[int(value)])))
    return out


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Natural water bodies in the chips of `input_images["image"]` as a GeoJSON FeatureCollection in lon/lat. Water
    that runs across neighbouring chips is merged into one polygon."""
    import numpy as np
    import shapely

    from . import data

    settings = _params(params)
    chips = data.chip_paths(Path(resolve_directory(input_images[IMAGE_INPUT], "*.tif*")))
    input_name = session.get_inputs()[0].name
    pieces: list[tuple[Any, float, float]] = []  # (polygon, mean probability, area in px) per chip region
    for path in chips:
        chip = _read_chip(path)
        x = data.normalise(chip.rgb)[np.newaxis, ...]
        probs = np.asarray(session.run(None, {input_name: x})[0], dtype=np.float32)[0, 0]
        for polygon, confidence in _polygons(probs, chip, settings):
            pieces.append((polygon, confidence, polygon.area))
    if not pieces:
        return {"type": "FeatureCollection", "features": []}

    merged = shapely.unary_union([p for p, _, _ in pieces])
    tree = shapely.STRtree([p for p, _, _ in pieces])
    features = []
    for polygon in getattr(merged, "geoms", [merged]):
        if polygon.geom_type != "Polygon" or polygon.is_empty:
            continue
        hits = tree.query(polygon, predicate="intersects")
        confidence = 0.0
        if len(hits):
            areas = np.array([pieces[i][2] for i in hits])
            values = np.array([pieces[i][1] for i in hits])
            confidence = float(np.average(values, weights=areas)) if areas.sum() > 0 else float(values.mean())
        features.append(
            {
                "type": "Feature",
                "properties": {"class": 1, "confidence": round(confidence, 4)},
                "geometry": shapely.geometry.mapping(polygon),
            }
        )
    return {"type": "FeatureCollection", "features": features}
