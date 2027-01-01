"""Convert roof regions to geographic polygons."""

from typing import Any

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from rasterio.features import shapes
from scipy.ndimage import label
from shapely import STRtree, union_all
from shapely.geometry import mapping, shape
from shapely.ops import transform as transform_geometry

from .data import _polygonal


def mask_to_polygons(
    class_map: np.ndarray,
    probs: np.ndarray,
    transform: Any,
    crs: Any,
    footprints: gpd.GeoDataFrame | None = None,
    min_area_m2: float = 0.0,
    simplify_tolerance_m: float = 0.0,
) -> list[dict]:
    """Vectorise connected roof regions, measuring area in an equal-area CRS."""
    to_metric = Transformer.from_crs(crs, 6933, always_xy=True).transform
    from_metric = Transformer.from_crs(6933, crs, always_xy=True).transform
    to_wgs84 = Transformer.from_crs(crs, 4326, always_xy=True).transform
    union = footprints.geometry.union_all() if footprints is not None else None
    features = []
    for class_id in range(1, 6):
        regions, count = label(class_map == class_id)
        for region in range(1, count + 1):
            pixels = regions == region
            confidence = float(np.clip(probs[class_id][pixels].mean(), 0, 1))
            for geometry, _ in shapes(pixels.astype(np.uint8), mask=pixels, transform=transform):
                polygon = shape(geometry)
                if union is not None:
                    polygon = polygon.intersection(union)
                polygon = _polygonal(polygon)
                if polygon is None:
                    continue
                metric = transform_geometry(to_metric, polygon)
                if metric.area < min_area_m2:
                    continue
                if simplify_tolerance_m > 0:
                    metric = metric.simplify(simplify_tolerance_m, preserve_topology=True)
                    polygon = transform_geometry(from_metric, metric)
                    if union is not None:
                        polygon = _polygonal(polygon.intersection(union))
                if polygon is None or polygon.is_empty:
                    continue
                parts = polygon.geoms if polygon.geom_type == "MultiPolygon" else [polygon]
                for part in parts:
                    features.append(
                        {
                            "type": "Feature",
                            "geometry": mapping(transform_geometry(to_wgs84, part)),
                            "properties": {"class": class_id, "confidence": confidence},
                        }
                    )
    return features


def merge_across_chips(
    features: list[dict],
    footprints: gpd.GeoDataFrame,
    min_area_m2: float = 0.0,
    simplify_tolerance_m: float = 0.0,
    gap_m: float = 0.05,
) -> list[dict]:
    """Join same-class polygons that meet at chip edges; confidence is the area-weighted mean of the pieces."""
    to_metric = Transformer.from_crs(4326, 6933, always_xy=True).transform
    to_wgs84 = Transformer.from_crs(6933, 4326, always_xy=True).transform
    outlines = footprints.to_crs(6933).geometry
    merged = []
    for class_id in sorted({f["properties"]["class"] for f in features}):
        members = [f for f in features if f["properties"]["class"] == class_id]
        pieces = [transform_geometry(to_metric, shape(f["geometry"])) for f in members]
        areas = np.array([p.area for p in pieces])
        confidences = np.array([f["properties"]["confidence"] for f in members])
        tree = STRtree(pieces)
        joined = union_all([p.buffer(gap_m, join_style="mitre") for p in pieces]).buffer(-gap_m, join_style="mitre")
        for roof in getattr(joined, "geoms", [joined]):
            if roof.is_empty or roof.area < min_area_m2:
                continue
            inside = tree.query(roof, predicate="dwithin", distance=gap_m)
            confidence = float(np.average(confidences[inside], weights=np.maximum(areas[inside], 1e-9)))
            if simplify_tolerance_m > 0:
                roof = roof.simplify(simplify_tolerance_m, preserve_topology=True)
                near = outlines.iloc[outlines.sindex.query(roof, predicate="intersects")]
                roof = roof.intersection(near.union_all())
            polygon = _polygonal(roof)
            if polygon is None:
                continue
            for part in getattr(polygon, "geoms", [polygon]):
                merged.append(
                    {
                        "type": "Feature",
                        "geometry": mapping(transform_geometry(to_wgs84, part)),
                        "properties": {"class": class_id, "confidence": confidence},
                    }
                )
    return merged
