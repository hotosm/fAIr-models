import json
from pathlib import Path
from typing import Any

import mercantile
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

CHIP_SIZE = 256
ZOOM = 19
TILE_X, TILE_Y = 321409, 283520  # Nacala, Mozambique
# RGB and roof class of each chip, west to east and over again; the stub session of test_serve.py tells the roofs
# apart by brightness.
CHIPS = (((230, 210, 190), "metal", 0), ((60, 40, 20), "thatch", 3))


def _write_rgb(path: Path, tile: mercantile.Tile, colour: tuple[int, int, int]) -> None:
    west, south, east, north = mercantile.bounds(tile)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=CHIP_SIZE,
        height=CHIP_SIZE,
        count=3,
        dtype="uint8",
        crs=CRS.from_epsg(4326),
        transform=from_bounds(west, south, east, north, CHIP_SIZE, CHIP_SIZE),
    ) as dst:
        for band, value in enumerate(colour, start=1):
            dst.write(np.full((CHIP_SIZE, CHIP_SIZE), value, dtype=np.uint8), band)


def _center_square(tile: mercantile.Tile) -> list[list[float]]:
    west, south, east, north = mercantile.bounds(tile)
    center_x, center_y = (west + east) / 2, (south + north) / 2
    half_width, half_height = (east - west) * 0.1, (north - south) * 0.1
    return [
        [center_x - half_width, center_y - half_height],
        [center_x + half_width, center_y - half_height],
        [center_x + half_width, center_y + half_height],
        [center_x - half_width, center_y + half_height],
        [center_x - half_width, center_y - half_height],
    ]


def create_toy_data(root: Path, columns: int = 2) -> dict[str, Any]:
    """A row of z19 chips, each of one colour with one building at its centre. The first two are in different
    z18 tiles, the blocks of the split."""
    chips_dir, labels_dir = root / "chips", root / "labels"
    for directory in (chips_dir, labels_dir):
        directory.mkdir()
    features = []
    tiles = [mercantile.Tile(TILE_X + index, TILE_Y, ZOOM) for index in range(columns)]
    for index, tile in enumerate(tiles):
        colour, name, label = CHIPS[index % len(CHIPS)]
        _write_rgb(chips_dir / f"OAM-{tile.x}-{tile.y}-{tile.z}.tif", tile, colour)
        features.append(
            {
                "type": "Feature",
                "properties": {"osm_id": 1000 + index, "class": name, "label": label},
                "geometry": {"type": "Polygon", "coordinates": [_center_square(tile)]},
            }
        )
    (labels_dir / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    west, south, _, north = mercantile.bounds(tiles[0])
    bbox = [west, south, mercantile.bounds(tiles[-1]).east, north]
    stac_path = root / "dataset-stac-item.json"
    stac_path.write_text(json.dumps(_build_dataset_stac_item(chips_dir, labels_dir, bbox), indent=2))
    return {"chips": chips_dir, "labels": labels_dir, "dataset_stac_item": stac_path}


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return create_toy_data(tmp_path_factory.mktemp("toy_dinov2_roof_material"))


@pytest.fixture
def wide_toy_dataset(tmp_path: Path) -> dict[str, Any]:
    """More chips than `predict_in_blocks` gives to one `predict` call."""
    return create_toy_data(tmp_path, columns=20)


def _build_dataset_stac_item(chips_dir: Path, labels_dir: Path, bbox: list[float]) -> dict[str, Any]:
    west, south, east, north = bbox
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "id": "toy-dinov2-roof-material",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
        },
        "bbox": bbox,
        "properties": {
            "datetime": "2026-12-26T00:00:00Z",
            "description": "Toy roof material dataset",
            "label:type": "vector",
            "label:tasks": ["classification"],
            "label:properties": ["class"],
            "label:classes": [{"name": "class", "classes": [name for _, name, _ in CHIPS]}],
            "label:description": "Roof material labels",
            "keywords": ["building", "polygon"],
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
