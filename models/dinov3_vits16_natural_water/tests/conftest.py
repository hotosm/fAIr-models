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
# z19 tiles near Pokhara, Nepal; X0 is the last column of a 4 x 4 block, so the chips span 2 blocks.
X0, Y0 = 4 * 94300 + 3, 4 * 54700
COLUMNS, ROWS = 3, 2
HALF = math.pi * 6378137  # half the width of the web mercator world, m
WATER = (60, 50, 200, 170)  # (col0, row0, col1, row1) px of the water body in each chip


def tile_bounds(x: int, y: int, z: int = ZOOM) -> tuple[float, float, float, float]:
    """(west, south, east, north) of an XYZ tile in EPSG:3857."""
    size = 2 * HALF / 2**z
    return -HALF + x * size, HALF - (y + 1) * size, -HALF + (x + 1) * size, HALF - y * size


def to_lonlat(mx: float, my: float) -> list[float]:
    return [math.degrees(mx / 6378137), math.degrees(2 * math.atan(math.exp(my / 6378137)) - math.pi / 2)]


def create_toy_data(root: Path) -> dict[str, Any]:
    """Six z19 chips (EPSG:3857, 256 px), each a noisy green-brown ground with one dark blue water body, and the
    water polygons as EPSG:4326 GeoJSON labels."""
    rng = np.random.default_rng(0)
    chips_dir = root / "chips"
    chips_dir.mkdir()
    features = []
    c0, r0, c1, r1 = WATER
    for i in range(COLUMNS * ROWS):
        x, y = X0 + i % COLUMNS, Y0 + i // COLUMNS
        west, south, east, north = tile_bounds(x, y)
        transform = from_bounds(west, south, east, north, CHIP_SIZE, CHIP_SIZE)
        rgb = np.stack(
            [
                rng.integers(90, 140, (CHIP_SIZE, CHIP_SIZE)),
                rng.integers(100, 150, (CHIP_SIZE, CHIP_SIZE)),
                rng.integers(50, 90, (CHIP_SIZE, CHIP_SIZE)),
            ]
        ).astype(np.uint8)
        rgb[0, r0:r1, c0:c1] = rng.integers(20, 40, (r1 - r0, c1 - c0))
        rgb[1, r0:r1, c0:c1] = rng.integers(40, 70, (r1 - r0, c1 - c0))
        rgb[2, r0:r1, c0:c1] = rng.integers(110, 150, (r1 - r0, c1 - c0))
        ring = [to_lonlat(*(transform * (c, r))) for c, r in ((c0, r0), (c1, r0), (c1, r1), (c0, r1), (c0, r0))]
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
    labels_dir.mkdir()
    (labels_dir / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    west, south, _, _ = tile_bounds(X0, Y0 + ROWS - 1)
    _, _, east, north = tile_bounds(X0 + COLUMNS - 1, Y0)
    bbox = [*to_lonlat(west, south), *to_lonlat(east, north)]
    stac_path = root / "dataset-stac-item.json"
    stac_path.write_text(json.dumps(_build_dataset_stac_item(chips_dir, labels_dir, bbox), indent=2))
    # The integration test predicts on the sample when it exists: synthetic chips need not look like water to the model.
    sample_dir = Path(__file__).parents[1] / "sample"
    predict_dir = sample_dir if any(sample_dir.glob("*.tif")) else chips_dir
    return {
        "chips": chips_dir,
        "labels": labels_dir,
        "dataset_stac_item": stac_path,
        "bbox": bbox,
        "predict_images": {"image": str(predict_dir)},
    }


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return create_toy_data(tmp_path_factory.mktemp("toy_dinov3_vits16_natural_water"))


def _build_dataset_stac_item(chips_dir: Path, labels_dir: Path, bbox: list[float]) -> dict[str, Any]:
    w, s, e, n = bbox
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "id": "toy-dinov3-vits16-natural-water",
        "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
        "bbox": bbox,
        "properties": {
            "datetime": "2026-12-19T00:00:00Z",
            "description": "Toy natural water dataset for dinov3-vits16-natural-water",
            "label:type": "vector",
            "label:tasks": ["segmentation"],
            "label:properties": ["natural"],
            "label:classes": [{"name": "natural", "classes": ["water"]}],
            "label:description": "Water body polygons",
            "keywords": ["water"],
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
