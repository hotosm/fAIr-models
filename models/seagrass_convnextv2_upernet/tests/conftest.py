"""Synthetic seagrass chips and labels for the model and integration tests.

Four 256 px zoom-23 chips near Hera, Timor-Leste (the training resolution, so they are used without resampling), in
two spatial blocks of the default block size. The left half of each chip is dark (seagrass, labelled) and the right
half bright (sand).
"""

import json
from pathlib import Path

import mercantile
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

ZOOM = 23
SIZE = 256
FIRST_X, ROW = 7123196, 4393840  # x divisible by 4: chips x, x+1 share a block, x+8, x+9 another
COLUMNS = (0, 1, 8, 9)
SEAGRASS_TAG = {"seamark:type": "seagrass"}


def _write_chip(path: Path, tile: mercantile.Tile) -> None:
    bounds = mercantile.xy_bounds(tile)
    rgb = np.empty((3, SIZE, SIZE), dtype=np.uint8)
    rgb[:, :, : SIZE // 2] = np.array([40, 70, 60], dtype=np.uint8)[:, None, None]
    rgb[:, :, SIZE // 2 :] = np.array([210, 200, 170], dtype=np.uint8)[:, None, None]
    noise = np.random.default_rng(tile.x).integers(0, 12, size=rgb.shape, dtype=np.uint8)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=SIZE,
        height=SIZE,
        count=3,
        dtype="uint8",
        crs="EPSG:3857",
        transform=from_bounds(bounds.left, bounds.bottom, bounds.right, bounds.top, SIZE, SIZE),
    ) as dst:
        dst.write(rgb + noise)


def _seagrass_half(tile: mercantile.Tile) -> dict:
    """The left half of a tile as an EPSG:4326 polygon."""
    b = mercantile.bounds(tile)
    middle = (b.west + b.east) / 2
    ring = [[b.west, b.south], [middle, b.south], [middle, b.north], [b.west, b.north], [b.west, b.south]]
    return {"type": "Feature", "properties": dict(SEAGRASS_TAG), "geometry": {"type": "Polygon", "coordinates": [ring]}}


def create_toy_data(root: Path) -> dict[str, Path]:
    chips = root / "chips"
    labels = root / "labels"
    chips.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    tiles = [mercantile.Tile(FIRST_X + column, ROW, ZOOM) for column in COLUMNS]
    for tile in tiles:
        _write_chip(chips / f"OAM-{tile.x}-{tile.y}-{tile.z}.tif", tile)
    features = [_seagrass_half(tile) for tile in tiles]
    (labels / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    west, north = mercantile.bounds(tiles[0]).west, mercantile.bounds(tiles[0]).north
    east, south = mercantile.bounds(tiles[-1]).east, mercantile.bounds(tiles[-1]).south
    item = {
        "type": "Feature",
        "stac_version": "1.1.0",
        "id": "toy-seagrass-convnextv2-upernet",
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
        },
        "bbox": [west, south, east, north],
        "properties": {
            "datetime": "2026-12-14T00:00:00Z",
            "description": "Synthetic seagrass meadows for integration testing",
            "label:type": "vector",
            "label:properties": ["seamark:type"],
            "label:tasks": ["segmentation"],
            "label:classes": [{"name": "seamark:type", "classes": ["seagrass"]}],
            "label:description": "Synthetic seagrass polygons on the dark half of each chip",
            "keywords": ["seagrass", "polygon"],
            "fair:user_id": "test",
            "version": "1",
            "deprecated": False,
            "license": "CC0-1.0",
            "providers": [{"name": "HOTOSM", "roles": ["producer"]}],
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
    return create_toy_data(tmp_path_factory.mktemp("seagrass"))
