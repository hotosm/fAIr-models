"""Synthetic road fixtures for the model and integration tests."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

# The smallest row fair.stac.splits.spatial_split fills with train, val and test.
CHIP_COUNT = 20


def create_toy_data(root: Path) -> dict[str, Path]:
    """Generate a row of CHIP_COUNT chips, with a two-chip road every four chips."""
    chips = root / "chips"
    labels = root / "labels"
    chips.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    # Each chip spans the zoom-20 tile its name gives, so the split sees the roads where the chips draw them.
    pixel = 360 / 2**20 / 64
    west, north = 85.517578125, 27.635786258487652
    features = []
    for col in range(CHIP_COUNT):
        x = west + col * 64 * pixel
        rgb = np.full((3, 64, 64), 30, dtype=np.uint8)
        rgb[:, 29:35, :] = 225
        with rasterio.open(
            chips / f"OAM-{773376 + col}-440477-20.tif",
            "w",
            driver="GTiff",
            width=64,
            height=64,
            count=3,
            dtype="uint8",
            crs="EPSG:4326",
            transform=from_origin(x, north, pixel, pixel),
        ) as dst:
            dst.write(rgb)
    y = north - 32 * pixel
    for block in range(0, CHIP_COUNT, 4):
        features.append(
            {
                "type": "Feature",
                "properties": {"highway": "unclassified"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [west + block * 64 * pixel, y],
                        [west + (block + 2) * 64 * pixel, y],
                    ],
                },
            }
        )
    (labels / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    east, south = west + CHIP_COUNT * 64 * pixel, north - 64 * pixel
    item = {
        "type": "Feature",
        "stac_version": "1.1.0",
        "id": "toy-chesapeake-rsc-v2",
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
        },
        "bbox": [west, south, east, north],
        "properties": {
            "datetime": "2026-11-06T00:00:00Z",
            "description": "Synthetic roads for integration testing",
            "label:type": "vector",
            "label:properties": ["highway"],
            "label:tasks": ["segmentation"],
            "label:classes": [{"name": "highway", "classes": ["unclassified"]}],
            "label:description": "Synthetic road centerlines",
            "keywords": ["road", "line"],
            "fair:user_id": "test",
            "version": "1",
            "deprecated": False,
            "license": "CC0-1.0",
            "providers": [{"name": "Isaac Corley", "roles": ["producer"]}],
        },
        "assets": {
            "chips-image": {"href": str(chips.resolve()), "type": "image/tiff", "roles": ["data"]},
            "labels": {"href": str(labels.resolve()), "type": "application/geo+json", "roles": ["labels"]},
        },
        "links": [],
    }
    stac = root / "dataset-stac-item.json"
    stac.write_text(json.dumps(item, indent=2))
    return {"chips": chips, "labels": labels, "dataset_stac_item": stac}


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return create_toy_data(tmp_path_factory.mktemp("chesapeake-roads"))
