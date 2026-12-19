"""Toy data for the step tests and the shared integration test: 16 OAM chips with synthetic panels and GeoJSON labels.

The chips form a 4x4 block of zoom-21 tiles that spans four 2x2 spatial-split blocks, so the split always has a train
and a validation side. Twelve chips carry two bright rectangles ("panels"), four are empty negatives.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mercantile
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

ZOOM = 21
TILE_XS = (971270, 971271, 971272, 971273)  # two 4-tile blocks along x (971270 // 4 != 971272 // 4)
TILE_YS = (998982, 998983, 998984, 998985)  # two 4-tile blocks along y
EMPTY_X = 971273  # chips of this column have no panels
CHIP_SIZE = 256
PANELS_PX = ((30, 40, 72, 64), (150, 160, 206, 190))  # x1, y1, x2, y2 in chip pixels


def _tile_names() -> list[tuple[str, int, int]]:
    return [(f"OAM-{x}-{y}-{ZOOM}.tif", x, y) for x in TILE_XS for y in TILE_YS]


def panel_polygon(bounds: mercantile.LngLatBbox, box: tuple[int, int, int, int]) -> dict[str, Any]:
    """Pixel box of a chip -> EPSG:4326 polygon, using the chip's tile bounds."""
    px_lon = (bounds.east - bounds.west) / CHIP_SIZE
    px_lat = (bounds.north - bounds.south) / CHIP_SIZE
    x1, y1, x2, y2 = box
    west, east = bounds.west + x1 * px_lon, bounds.west + x2 * px_lon
    north, south = bounds.north - y1 * px_lat, bounds.north - y2 * px_lat
    return {
        "type": "Polygon",
        "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
    }


def create_toy_data(root: Path) -> dict[str, Path]:
    chips_dir = root / "chips"
    chips_dir.mkdir()
    rng = np.random.default_rng(0)
    features: list[dict[str, Any]] = []
    for name, x, y in _tile_names():
        bounds = mercantile.bounds(x, y, ZOOM)
        pixels = rng.integers(20, 80, (3, CHIP_SIZE, CHIP_SIZE), dtype=np.uint8)
        if x != EMPTY_X:
            for x1, y1, x2, y2 in PANELS_PX:
                pixels[:, y1:y2, x1:x2] = rng.integers(170, 255, (3, 1, 1), dtype=np.uint8)
                features.append(
                    {
                        "type": "Feature",
                        "properties": {"generator:source": "solar"},
                        "geometry": panel_polygon(bounds, (x1, y1, x2, y2)),
                    }
                )
        transform = from_bounds(bounds.west, bounds.south, bounds.east, bounds.north, CHIP_SIZE, CHIP_SIZE)
        with rasterio.open(
            chips_dir / name,
            "w",
            driver="GTiff",
            width=CHIP_SIZE,
            height=CHIP_SIZE,
            count=3,
            dtype="uint8",
            crs=CRS.from_epsg(4326),
            transform=transform,
        ) as dst:
            dst.write(pixels)

    labels_dir = root / "labels"
    labels_dir.mkdir()
    (labels_dir / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    stac_path = root / "dataset-stac-item.json"
    stac_path.write_text(json.dumps(_build_dataset_stac_item(chips_dir, labels_dir), indent=2))
    return {"chips": chips_dir, "labels": labels_dir, "dataset_stac_item": stac_path}


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return create_toy_data(tmp_path_factory.mktemp("toy_rfdetr_n_solar_panels"))


def _build_dataset_stac_item(chips_dir: Path, labels_dir: Path) -> dict[str, Any]:
    west = mercantile.bounds(TILE_XS[0], TILE_YS[0], ZOOM).west
    north = mercantile.bounds(TILE_XS[0], TILE_YS[0], ZOOM).north
    east = mercantile.bounds(TILE_XS[-1], TILE_YS[-1], ZOOM).east
    south = mercantile.bounds(TILE_XS[-1], TILE_YS[-1], ZOOM).south
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "id": "toy-rfdetr-n-solar-panels",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
        },
        "bbox": [west, south, east, north],
        "properties": {
            "datetime": "2026-12-01T00:00:00Z",
            "description": "Toy solar panel detection dataset",
            "label:type": "vector",
            "label:tasks": ["object-detection"],
            "label:properties": ["generator:source"],
            "label:classes": [{"name": "generator:source", "classes": ["solar"]}],
            "label:description": "Solar panel polygons",
            "keywords": ["solar-panel", "object-detection", "polygon"],
            "fair:user_id": "test",
            "version": "1",
            "deprecated": False,
            "license": "ODbL-1.0",
            "providers": [{"name": "HOTOSM", "roles": ["producer"], "url": "https://www.hotosm.org"}],
        },
        "assets": {
            "chips-image": {"href": str(chips_dir), "type": "image/tiff", "roles": ["data"]},
            "labels": {"href": str(labels_dir), "type": "application/geo+json", "roles": ["labels"]},
        },
        "links": [],
    }
