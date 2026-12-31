import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

ZOOM = 19
CHIP_SIZE = 256
X0, Y0 = (
    4 * 94530 + 3,
    4 * 54900,
)  # z19 tiles near Banepa, Nepal; x0 is the last column of a 4 x 4 block, so the chips span 3 blocks
COLUMNS, ROWS = 24, 1
HALF = math.pi * 6378137  # half the width of the web mercator world, m
BUILDINGS = ((40, 40, 110, 100), (150, 60, 220, 130), (60, 160, 130, 230))  # (col0, row0, col1, row1) px of each chip


def tile_bounds(x: int, y: int, z: int = ZOOM) -> tuple[float, float, float, float]:
    """(west, south, east, north) of an XYZ tile in EPSG:3857."""
    size = 2 * HALF / 2**z
    return -HALF + x * size, HALF - (y + 1) * size, -HALF + (x + 1) * size, HALF - y * size


def to_lonlat(mx: float, my: float) -> list[float]:
    return [math.degrees(mx / 6378137), math.degrees(2 * math.atan(math.exp(my / 6378137)) - math.pi / 2)]


def create_toy_data(root: Path) -> dict[str, Any]:
    """Twenty-four z19 chips (EPSG:3857, 256 px) with three bright rectangular buildings each on a noisy dark ground,
    and their labels."""
    rng = np.random.default_rng(0)
    chips_dir = root / "chips"
    chips_dir.mkdir()
    features = []
    for i in range(COLUMNS * ROWS):
        x, y = X0 + i % COLUMNS, Y0 + i // COLUMNS
        west, south, east, north = tile_bounds(x, y)
        transform = from_bounds(west, south, east, north, CHIP_SIZE, CHIP_SIZE)
        rgb = rng.integers(40, 90, (3, CHIP_SIZE, CHIP_SIZE), dtype=np.uint8)
        for c0, r0, c1, r1 in BUILDINGS:
            rgb[:, r0:r1, c0:c1] = rng.integers(200, 240, (3, 1, 1), dtype=np.uint8)
            ring = [to_lonlat(*(transform * (c, r))) for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1), (c0, r0))]
            features.append(
                {
                    "type": "Feature",
                    "properties": {"building": "yes"},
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
    labels_dir.mkdir()
    (labels_dir / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    west, south, _, _ = tile_bounds(X0, Y0 + ROWS - 1)
    _, _, east, north = tile_bounds(X0 + COLUMNS - 1, Y0)
    bbox = [*to_lonlat(west, south), *to_lonlat(east, north)]
    stac_path = root / "dataset-stac-item.json"
    stac_path.write_text(json.dumps(_build_dataset_stac_item(chips_dir, labels_dir, bbox), indent=2))
    # The model finds no buildings in the synthetic chips, so models/test_integration.py predicts on the sample instead.
    # Its only GeoTIFF is image.tif, the sample's chips as one COG, which predict reads as a single image.
    sample_chips = Path(__file__).parents[1] / "sample"
    return {
        "chips": chips_dir,
        "labels": labels_dir,
        "dataset_stac_item": stac_path,
        "predict_images": {"image": str(sample_chips)},
    }


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return create_toy_data(tmp_path_factory.mktemp("toy_dinov3_convnext_buildings"))


def _build_dataset_stac_item(chips_dir: Path, labels_dir: Path, bbox: list[float]) -> dict[str, Any]:
    w, s, e, n = bbox
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "id": "toy-dinov3-convnext-buildings",
        "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
        "bbox": bbox,
        "properties": {
            "datetime": "2026-10-21T00:00:00Z",
            "description": "Toy buildings dataset for dinov3-convnext-buildings",
            "label:type": "vector",
            "label:tasks": ["segmentation"],
            "label:properties": ["building"],
            "label:classes": [{"name": "building", "classes": ["yes"]}],
            "label:description": "Segmentation labels",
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
