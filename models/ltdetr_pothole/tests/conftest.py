import json
from pathlib import Path
from typing import Any

import mercantile
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

ZOOM = 22
CHIP_SIZE = 256
BLOCK_COUNT = 6
# z22 tiles near Kudule road, Baglung, Nepal: about 3.3 cm per pixel, the zoom the model is served at.
TILE_X, TILE_Y = 3071040, 1753248
POTHOLE = (110, 110, 146, 146)  # (col0, row0, col1, row1) px of each chip


def _tiles() -> list[tuple[int, int]]:
    """One tile per 8 x 8 block, so each block is one window."""
    return [(TILE_X + 8 * block, TILE_Y) for block in range(BLOCK_COUNT)]


def create_toy_data(root: Path) -> dict[str, Any]:
    """Six z22 chips (EPSG:3857) of noisy road grey, each with one dark square pothole, and their labels."""
    rng = np.random.default_rng(0)
    chips_dir, labels_dir = root / "chips", root / "labels"
    chips_dir.mkdir()
    labels_dir.mkdir()
    features = []
    for x, y in _tiles():
        bounds = mercantile.xy_bounds(x, y, ZOOM)
        transform = from_bounds(bounds.left, bounds.bottom, bounds.right, bounds.top, CHIP_SIZE, CHIP_SIZE)
        rgb = rng.integers(110, 160, (3, CHIP_SIZE, CHIP_SIZE), dtype=np.uint8)
        c0, r0, c1, r1 = POTHOLE
        rgb[:, r0:r1, c0:c1] = rng.integers(20, 50, (3, r1 - r0, c1 - c0), dtype=np.uint8)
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
        ring = [
            list(mercantile.lnglat(*(transform * (c, r))))
            for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1), (c0, r0))
        ]
        features.append(
            {
                "type": "Feature",
                "properties": {"class": "pothole", "label": 1},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        )
    (labels_dir / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    west, south, _, _ = mercantile.bounds(*_tiles()[0], ZOOM)
    _, _, east, north = mercantile.bounds(*_tiles()[-1], ZOOM)
    stac_path = root / "dataset-stac-item.json"
    stac_path.write_text(json.dumps(_build_dataset_stac_item(chips_dir, labels_dir, [west, south, east, north])))
    return {"chips": chips_dir, "labels": labels_dir, "dataset_stac_item": stac_path}


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return create_toy_data(tmp_path_factory.mktemp("toy_ltdetr_pothole"))


def _build_dataset_stac_item(chips_dir: Path, labels_dir: Path, bbox: list[float]) -> dict:
    west, south, east, north = bbox
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "id": "toy-ltdetr-pothole",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
        },
        "bbox": bbox,
        "properties": {
            "datetime": "2026-12-27T00:00:00Z",
            "description": "Toy pothole dataset",
            "label:type": "vector",
            "label:tasks": ["detection"],
            "label:properties": ["class"],
            "label:classes": [{"name": "class", "classes": ["pothole"]}],
            "label:description": "Pothole boxes",
            "keywords": ["pothole"],
            "fair:user_id": "test",
            "version": "1",
            "deprecated": False,
            "license": "CC-BY-4.0",
            "providers": [{"name": "HOTOSM", "roles": ["producer"], "url": "https://www.hotosm.org"}],
        },
        "assets": {
            "chips": {"href": str(chips_dir), "type": "image/tiff", "roles": ["data"]},
            "labels": {"href": str(labels_dir), "type": "application/geo+json", "roles": ["labels"]},
        },
        "links": [],
    }
