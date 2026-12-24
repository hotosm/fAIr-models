"""Synthetic spatial vectorisation checks."""

import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box, shape

from models.roof_material_segmentation.vectorize import mask_to_polygons


def test_region_geometry_and_mean_confidence() -> None:
    classes = np.array([[1, 1, 0], [1, 0, 1]], dtype=np.uint8)
    probs = np.zeros((6, 2, 3), dtype=np.float32)
    probs[1] = [[0.6, 0.9, 0], [0.75, 0, 0.8]]
    probs[0] = 1 - probs[1]
    features = mask_to_polygons(classes, probs, from_origin(0, 2, 1, 1), 3857)
    assert len(features) == 2
    polygons = gpd.GeoSeries([shape(f["geometry"]) for f in features], crs=4326).to_crs(3857)
    expected = [box(0, 1, 2, 2).union(box(0, 0, 1, 1)), box(2, 0, 3, 1)]
    for polygon, region in zip(polygons, expected, strict=True):
        assert polygon.symmetric_difference(region).area < 1e-8
    assert [f["properties"]["confidence"] for f in features] == pytest.approx([0.75, 0.8])


def test_merge_across_chips() -> None:
    import geopandas as gpd
    from shapely.geometry import box, mapping, shape

    from models.roof_material_segmentation.vectorize import merge_across_chips

    def piece(x0: float, x1: float, class_id: int, confidence: float) -> dict:
        return {
            "type": "Feature",
            "geometry": mapping(box(x0, 0.0, x1, 1e-4)),
            "properties": {"class": class_id, "confidence": confidence},
        }

    footprints = gpd.GeoDataFrame(geometry=[box(0.0, 0.0, 1e-3, 1e-4)], crs=4326)
    pieces = [
        piece(0.0, 1e-4, 1, 0.9),
        piece(1e-4, 4e-4, 1, 0.5),  # same roof, next chip
        piece(4e-4, 5e-4, 2, 0.8),  # touching, other class
        piece(8e-4, 9e-4, 1, 0.7),  # same class, far away
    ]
    out = merge_across_chips(pieces, footprints)
    assert sorted((f["properties"]["class"], round(f["properties"]["confidence"], 2)) for f in out) == [
        (1, 0.6),
        (1, 0.7),
        (2, 0.8),
    ]
    widest = max((shape(f["geometry"]) for f in out), key=lambda g: g.area)
    assert abs(widest.bounds[2] - widest.bounds[0] - 4e-4) < 1e-6
    assert merge_across_chips([], footprints) == []
