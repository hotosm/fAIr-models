"""Deterministic toy chips and labels for waste-grid pipeline tests."""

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

CHIP_COUNT = 24
CHIP_PIXELS = 64
TILE_X, TILE_Y, ZOOM = 1546904, 880963, 21  # a row of z21 tiles near Banepa, Nepal

_WEST, _SOUTH, _, _ = mercantile.bounds(TILE_X, TILE_Y, ZOOM)
_, _, _EAST, _NORTH = mercantile.bounds(TILE_X + CHIP_COUNT - 1, TILE_Y, ZOOM)
_GEOMETRY = {
    "type": "Polygon",
    "coordinates": [[[_WEST, _SOUTH], [_EAST, _SOUTH], [_EAST, _NORTH], [_WEST, _NORTH], [_WEST, _SOUTH]]],
}
_BBOX = [_WEST, _SOUTH, _EAST, _NORTH]
_PRETRAINED_URL = (
    "https://raw.githubusercontent.com/GIScience/solid-waste-detection-for-fAIr/"
    "9f62fd1e4de6905a38620c195a6e62bcef280956/data/checkpoint/checkpoint_v1_extra_large.pt"
)


def create_toy_data(root: Path) -> dict[str, Path]:
    chips_dir = root / "chips"
    chips_dir.mkdir()

    features = []
    for index in range(CHIP_COUNT):
        west, south, east, north = mercantile.bounds(TILE_X + index, TILE_Y, ZOOM)
        transform = from_bounds(west, south, east, north, CHIP_PIXELS, CHIP_PIXELS)
        rgb = np.full((3, CHIP_PIXELS, CHIP_PIXELS), 32, dtype=np.uint8)
        rgb[:, :, : CHIP_PIXELS // 2] = 224
        with rasterio.open(
            chips_dir / f"OAM-{TILE_X + index}-{TILE_Y}-{ZOOM}.tif",
            "w",
            driver="GTiff",
            width=CHIP_PIXELS,
            height=CHIP_PIXELS,
            count=3,
            dtype="uint8",
            crs=CRS.from_epsg(4326),
            transform=transform,
        ) as dst:
            dst.write(rgb)
        middle = (west + east) / 2
        for left, right, label in ((west, middle, 1), (middle, east, 0)):
            features.append(
                {
                    "type": "Feature",
                    "properties": {"class": "waste" if label == 1 else "background", "label": label},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[left, south], [right, south], [right, north], [left, north], [left, south]]],
                    },
                }
            )

    labels_dir = root / "labels"
    labels_dir.mkdir()
    (labels_dir / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    stac_path = root / "dataset-stac-item.json"
    stac_path.write_text(json.dumps(_build_dataset_stac_item(chips_dir, labels_dir), indent=2))
    return {"chips": chips_dir, "labels": labels_dir, "dataset_stac_item": stac_path}


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return create_toy_data(tmp_path_factory.mktemp("toy_waste_grid"))


@pytest.fixture(scope="session")
def pretrained_weights(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Download the real two-class classifier used as the training base."""
    from upath import UPath

    checkpoint = tmp_path_factory.mktemp("yolo26xcls_weights") / "best.pt"
    checkpoint.write_bytes(UPath(_PRETRAINED_URL).read_bytes())
    return str(checkpoint)


def _build_dataset_stac_item(chips_dir: Path, labels_dir: Path) -> dict[str, Any]:
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": [
            "https://stac-extensions.github.io/label/v1.0.1/schema.json",
        ],
        "id": "toy-waste-grid",
        "geometry": _GEOMETRY,
        "bbox": _BBOX,
        "properties": {
            "datetime": "2024-01-01T00:00:00Z",
            "description": "Toy waste-grid dataset",
            "label:type": "vector",
            "label:tasks": ["segmentation"],
            "label:properties": ["class"],
            "label:classes": [{"name": "class", "classes": ["background", "waste"]}],
            "label:description": "Polygon labels covering the left half of the mosaic",
            "keywords": ["solid-waste", "polygon"],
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
