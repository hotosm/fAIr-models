import json
from pathlib import Path
from typing import Any

import mercantile
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

CHIP_COUNT = 20
CHIP_SIZE = 256
BUILDING_PX = 40
BUILDING_ORIGINS_PX = ((30, 30), (110, 140), (190, 60))
# Each chip spans the width of the z18 tile its name gives, so the split sees the labels.
TILE_X, TILE_Y = 193331, 110148
_TILE = mercantile.bounds(TILE_X, TILE_Y, 18)
BASE_LON, BASE_LAT, STEP = _TILE.west, _TILE.south, _TILE.east - _TILE.west
CLASSES = ("undamaged", "damaged")  # class values 1, 2
_GEOMETRY = {
    "type": "Polygon",
    "coordinates": [
        [
            [BASE_LON, BASE_LAT],
            [BASE_LON + CHIP_COUNT * STEP, BASE_LAT],
            [BASE_LON + CHIP_COUNT * STEP, BASE_LAT + STEP],
            [BASE_LON, BASE_LAT + STEP],
            [BASE_LON, BASE_LAT],
        ]
    ],
}
_BBOX = [BASE_LON, BASE_LAT, BASE_LON + CHIP_COUNT * STEP, BASE_LAT + STEP]


def building_polygon(lon: float, lat: float, px: int, py: int, size_px: int = BUILDING_PX) -> dict[str, Any]:
    px_deg = STEP / CHIP_SIZE
    west, east = lon + px * px_deg, lon + (px + size_px) * px_deg
    north, south = lat + STEP - py * px_deg, lat + STEP - (py + size_px) * px_deg
    return {
        "type": "Polygon",
        "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
    }


def create_toy_data(root: Path) -> dict[str, Path]:
    chips_dir = root / "chips"
    chips_dir.mkdir()
    rng = np.random.default_rng(0)
    for i in range(CHIP_COUNT):
        lon = BASE_LON + i * STEP
        transform = from_bounds(lon, BASE_LAT, lon + STEP, BASE_LAT + STEP, CHIP_SIZE, CHIP_SIZE)
        with rasterio.open(
            chips_dir / f"OAM-{TILE_X + i}-{TILE_Y}-18.tif",
            "w",
            driver="GTiff",
            width=CHIP_SIZE,
            height=CHIP_SIZE,
            count=3,
            dtype="uint8",
            crs=CRS.from_epsg(4326),
            transform=transform,
        ) as dst:
            dst.write(rng.integers(0, 255, (3, CHIP_SIZE, CHIP_SIZE), dtype=np.uint8))

    labels_dir = root / "labels"
    labels_dir.mkdir()
    features = [
        {
            "type": "Feature",
            # raw class name + the class value fAIr writes in `label` before training (fair.stac.label_classes)
            "properties": {"class": CLASSES[(i + k) % 2], "label": (i + k) % 2 + 1},
            "geometry": building_polygon(BASE_LON + i * STEP, BASE_LAT, px, py),
        }
        for i in range(CHIP_COUNT)
        for k, (px, py) in enumerate(BUILDING_ORIGINS_PX)
    ]
    (labels_dir / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    stac_path = root / "dataset-stac-item.json"
    stac_path.write_text(json.dumps(_build_dataset_stac_item(chips_dir, labels_dir), indent=2))
    return {"chips": chips_dir, "labels": labels_dir, "dataset_stac_item": stac_path}


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return create_toy_data(tmp_path_factory.mktemp("toy_ffdamage_xbd"))


def _build_dataset_stac_item(chips_dir: Path, labels_dir: Path) -> dict[str, Any]:
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "id": "toy-ffdamage-xbd",
        "geometry": _GEOMETRY,
        "bbox": _BBOX,
        "properties": {
            "datetime": "2026-05-18T00:00:00Z",
            "description": "Toy post-event building damage dataset",
            "label:type": "vector",
            "label:tasks": ["object-detection"],
            "label:properties": ["class"],
            "label:classes": [{"name": "class", "classes": ["damaged", "undamaged"]}],
            "label:description": "Building footprints with their damage class",
            "keywords": ["building", "object-detection", "polygon"],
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
