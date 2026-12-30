"""Deterministic toy OAM chips and rotated-box labels for rooftop-tank pipeline tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

CHIP_COUNT = 12
CHIP_SIZE = 256
TILE_X0, TILE_Y, ZOOM = 3090600, 1761300, 22
# Chips sit 8 tiles apart so each one is its own spatial block at the default block_size of 8.
TILE_STRIDE = 8
STEP_DEG = 0.0001
BASE_LON, BASE_LAT = 85.27, 27.68
TANK_PX = 28
TANK_CENTRES_PX = ((60, 60), (180, 90), (110, 190))

_WEST, _EAST = BASE_LON, BASE_LON + CHIP_COUNT * STEP_DEG
_SOUTH, _NORTH = BASE_LAT, BASE_LAT + STEP_DEG
_GEOMETRY = {
    "type": "Polygon",
    "coordinates": [[[_WEST, _SOUTH], [_EAST, _SOUTH], [_EAST, _NORTH], [_WEST, _NORTH], [_WEST, _SOUTH]]],
}
_BBOX = [_WEST, _SOUTH, _EAST, _NORTH]


def chip_name(i: int) -> str:
    return f"OAM-{TILE_X0 + i * TILE_STRIDE}-{TILE_Y}-{ZOOM}.tif"


def tank_polygon(chip_lon: float, cx: float, cy: float, size_px: int = TANK_PX, angle_deg: float = 20.0) -> dict:
    """Rotated square of `size_px` centred at pixel (cx, cy) of the chip whose west edge is `chip_lon`."""
    deg_per_px = STEP_DEG / CHIP_SIZE
    half = size_px / 2
    a = math.radians(angle_deg)
    ring = []
    for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half)):
        px = cx + dx * math.cos(a) - dy * math.sin(a)
        py = cy + dx * math.sin(a) + dy * math.cos(a)
        ring.append([chip_lon + px * deg_per_px, _NORTH - py * deg_per_px])
    return {"type": "Polygon", "coordinates": [[*ring, ring[0]]]}


def create_toy_data(root: Path) -> dict[str, Any]:
    chips_dir = root / "chips"
    chips_dir.mkdir()
    rng = np.random.default_rng(0)
    for i in range(CHIP_COUNT):
        lon = BASE_LON + i * STEP_DEG
        image = rng.integers(40, 90, (3, CHIP_SIZE, CHIP_SIZE), dtype=np.uint8)
        for cx, cy in TANK_CENTRES_PX:  # bright square roofs stand in for tanks
            half = TANK_PX // 2
            image[:, cy - half : cy + half, cx - half : cx + half] = 230
        with rasterio.open(
            chips_dir / chip_name(i),
            "w",
            driver="GTiff",
            width=CHIP_SIZE,
            height=CHIP_SIZE,
            count=3,
            dtype="uint8",
            crs=CRS.from_epsg(4326),
            transform=from_bounds(lon, _SOUTH, lon + STEP_DEG, _NORTH, CHIP_SIZE, CHIP_SIZE),
        ) as dst:
            dst.write(image)

    labels_dir = root / "labels"
    labels_dir.mkdir()
    features = [
        {
            "type": "Feature",
            "properties": {"class": "rooftop_tank", "label": 1},
            "geometry": tank_polygon(BASE_LON + i * STEP_DEG, cx, cy, angle_deg=0.0),
        }
        for i in range(CHIP_COUNT)
        for cx, cy in TANK_CENTRES_PX
    ]
    (labels_dir / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    stac_path = root / "dataset-stac-item.json"
    stac_path.write_text(json.dumps(_build_dataset_stac_item(chips_dir, labels_dir), indent=2))
    return {"chips": chips_dir, "labels": labels_dir, "dataset_stac_item": stac_path}


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return create_toy_data(tmp_path_factory.mktemp("toy_yolo_rooftop_tanks"))


@pytest.fixture(scope="session")
def base_weights(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Random-init YOLO26n detector, so step tests run offline; accuracy is not under test."""
    from ultralytics import YOLO

    path = tmp_path_factory.mktemp("weights") / "yolo26n_random.pt"
    YOLO("yolo26n.yaml", task="detect").save(str(path))
    return str(path)


@pytest.fixture()
def step_hyperparameters(base_hyperparameters: dict[str, Any]) -> dict[str, Any]:
    return {**base_hyperparameters, "batch_size": 4, "chip_size": 64, "workers": 0}


def _build_dataset_stac_item(chips_dir: Path, labels_dir: Path) -> dict[str, Any]:
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "id": "toy-yolo-rooftop-tanks",
        "geometry": _GEOMETRY,
        "bbox": _BBOX,
        "properties": {
            "datetime": "2026-11-01T00:00:00Z",
            "description": "Toy rooftop-tank detection dataset",
            "label:type": "vector",
            "label:tasks": ["object-detection"],
            "label:properties": ["class"],
            "label:classes": [{"name": "class", "classes": ["rooftop_tank"]}],
            "label:description": "Rotated-box polygons around rooftop water tanks",
            "keywords": ["rooftop-tank", "object-detection", "polygon"],
            "fair:user_id": "test",
            "version": "1",
            "deprecated": False,
            "license": "CC-BY-4.0",
            "providers": [{"name": "HOTOSM", "roles": ["producer"], "url": "https://www.hotosm.org"}],
        },
        "assets": {
            "chips-image": {"href": str(chips_dir), "type": "image/tiff", "roles": ["data"]},
            "labels": {"href": str(labels_dir), "type": "application/geo+json", "roles": ["labels"]},
        },
        "links": [],
    }
