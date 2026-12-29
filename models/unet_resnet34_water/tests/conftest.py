"""Fixtures, toy dataset builder, and telemetry mocks for the water model tests."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

ZOOM = 18
CHIP_SIZE = 256
# Real z18 Web Mercator tiles near St Petersburg (matching fair:preview).
# X0 % 4 == 3, so the 3x2 grid spans two 4x4 spatial blocks for split_dataset.
X0, Y0 = 153227, 76305
COLUMNS, ROWS = 3, 2
HALF = math.pi * 6378137
WATER_BOX = (64, 64, 192, 192)  # (col0, row0, col1, row1) px per chip


def _tile_bounds(x: int, y: int, z: int = ZOOM) -> tuple[float, float, float, float]:
    """(west, south, east, north) of an XYZ tile in EPSG:3857."""
    size = 2 * HALF / 2**z
    return -HALF + x * size, HALF - (y + 1) * size, -HALF + (x + 1) * size, HALF - y * size


def _to_lonlat(mx: float, my: float) -> list[float]:
    return [math.degrees(mx / 6378137), math.degrees(2 * math.atan(math.exp(my / 6378137)) - math.pi / 2)]


def create_toy_data(root: Path) -> dict[str, Path]:
    """Create six z18 RGB chips (EPSG:3857, 256 px) with synthetic water polygons and a STAC item."""
    rng = np.random.default_rng(0)
    chips_dir = root / "chips"
    chips_dir.mkdir(exist_ok=True)
    features = []
    c0, r0, c1, r1 = WATER_BOX

    for i in range(COLUMNS * ROWS):
        x, y = X0 + i % COLUMNS, Y0 + i // COLUMNS
        west, south, east, north = _tile_bounds(x, y)
        transform = from_bounds(west, south, east, north, CHIP_SIZE, CHIP_SIZE)
        rgb = rng.integers(80, 140, (3, CHIP_SIZE, CHIP_SIZE), dtype=np.uint8)
        rgb[0, r0:r1, c0:c1] = 20
        rgb[1, r0:r1, c0:c1] = 70
        rgb[2, r0:r1, c0:c1] = 160
        ring = [_to_lonlat(*(transform * (c, r))) for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1), (c0, r0))]
        features.append(
            {
                "type": "Feature",
                "properties": {"natural": "water"},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        )
        with rasterio.open(
            chips_dir / f"OAM-{x}-{y}-{ZOOM}.tif",
            "w",
            driver="GTiff",
            width=CHIP_SIZE,
            height=CHIP_SIZE,
            count=3,
            dtype="uint8",
            crs=CRS.from_epsg(3857),
            transform=transform,
        ) as dst:
            dst.write(rgb)

    labels_dir = root / "labels"
    labels_dir.mkdir(exist_ok=True)
    labels_path = labels_dir / "labels.geojson"
    labels_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    west, south, _, _ = _tile_bounds(X0, Y0 + ROWS - 1)
    _, _, east, north = _tile_bounds(X0 + COLUMNS - 1, Y0)
    bbox = [*_to_lonlat(west, south), *_to_lonlat(east, north)]
    stac_path = root / "dataset-stac-item.json"
    stac_path.write_text(json.dumps(_build_dataset_stac_item(chips_dir, labels_dir, bbox), indent=2))
    return {"chips": chips_dir, "labels": labels_path, "dataset_stac_item": stac_path}


def _build_dataset_stac_item(chips_dir: Path, labels_dir: Path, bbox: list[float]) -> dict[str, Any]:
    w, s, e, n = bbox
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "id": "toy-unet-resnet34-water",
        "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
        "bbox": bbox,
        "properties": {
            "datetime": "2026-12-28T00:00:00Z",
            "description": "Toy surface-water dataset for unet-resnet34-water",
            "label:type": "vector",
            "label:tasks": ["semantic-segmentation"],
            "label:properties": ["natural"],
            "label:classes": [{"name": "natural", "classes": ["water"]}],
            "label:description": "Synthetic water polygons tagged natural=water",
            "keywords": ["surface-water", "polygon"],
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


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return create_toy_data(tmp_path_factory.mktemp("toy_unet_resnet34_water"))


@pytest.fixture(scope="session")
def toy_dataset(generate_toy_dataset: dict[str, Path]) -> dict[str, Path]:
    return generate_toy_dataset


@pytest.fixture
def toy_chips(toy_dataset: dict[str, Path]) -> Path:
    return toy_dataset["chips"]


@pytest.fixture
def toy_labels(toy_dataset: dict[str, Path]) -> Path:
    return toy_dataset["labels"]


@contextmanager
def _noop_context(*args: Any, **kwargs: Any):
    yield


@pytest.fixture(autouse=True)
def mock_instrumentation():
    from models.unet_resnet34_water import pipeline

    with (
        patch.object(pipeline, "mlflow_training_context", _noop_context),
        patch.object(pipeline, "log_metadata"),
        patch.object(pipeline, "log_evaluation_results"),
        patch("fair.zenml.metrics.log_metadata"),
        patch("mlflow.log_metric"),
    ):
        yield
