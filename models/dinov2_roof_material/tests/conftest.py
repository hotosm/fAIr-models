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
# RGB of each chip, west to east; the stub session of test_serve.py tells the roofs apart by brightness.
CHIP_COLOURS = ((230, 210, 190), (60, 40, 20))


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


def create_toy_data(root: Path) -> dict[str, Any]:
    """Two z19 chips side by side, each of one colour with one building at its centre."""
    chips_dir, labels_dir = root / "chips", root / "labels"
    for directory in (chips_dir, labels_dir):
        directory.mkdir()
    features = []
    for index, colour in enumerate(CHIP_COLOURS):
        tile = mercantile.Tile(TILE_X + index, TILE_Y, ZOOM)
        _write_rgb(chips_dir / f"OAM-{tile.x}-{tile.y}-{tile.z}.tif", tile, colour)
        features.append(
            {
                "type": "Feature",
                "properties": {"osm_id": 1000 + index},
                "geometry": {"type": "Polygon", "coordinates": [_center_square(tile)]},
            }
        )
    (labels_dir / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return {"chips": chips_dir, "labels": labels_dir}


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return create_toy_data(tmp_path_factory.mktemp("toy_dinov2_roof_material"))
