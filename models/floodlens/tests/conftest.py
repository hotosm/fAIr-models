"""Synthetic, georeferenced chip fixture for adapter tests (not release sample)."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import transform_geom


def create_toy_data(root: Path) -> dict[str, Path]:
    root = Path(root)
    folder = root / "chips"
    folder.mkdir(parents=True, exist_ok=True)
    features = []
    z = 19
    world = 20037508.342789244
    size = 2 * world / 2**z
    for x in [100000, 100004]:
        y = 100000
        left = -world + x * size
        r = left + size
        t = world - y * size
        b = t - size
        rgb = np.zeros((3, 256, 256), np.uint8)
        rgb[0, :, :128] = 30
        rgb[1, :, :128] = 90
        rgb[2, :, :128] = 150
        rgb[:, :, 128:] = 160
        path = folder / f"OAM-{x}-{y}-{z}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=256,
            height=256,
            count=3,
            dtype="uint8",
            crs="EPSG:3857",
            transform=from_bounds(left, b, r, t, 256, 256),
        ) as f:
            f.write(rgb)
        for k, (a, c) in enumerate([(left, (left + r) / 2), ((left + r) / 2, r)]):
            polygon = {
                "type": "Polygon",
                "coordinates": [[(a, b), (c, b), (c, t), (a, t), (a, b)]],
            }
            features.append(
                {
                    "type": "Feature",
                    "geometry": transform_geom("EPSG:3857", "EPSG:4326", polygon),
                    "properties": {
                        "label": 1 - k,
                        "class": "water" if k == 0 else "non-water",
                    },
                }
            )
    labels_dir = root / "labels"
    labels_dir.mkdir(exist_ok=True)
    labels = labels_dir / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    polygons = [f["geometry"]["coordinates"] for f in features]
    points = [point for polygon in polygons for point in polygon[0]]
    xs, ys = zip(*points, strict=True)
    west, south, east, north = min(xs), min(ys), max(xs), max(ys)
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    item = {
        "type": "Feature",
        "id": "toy-floodlens",
        "stac_version": "1.1.0",
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "bbox": [west, south, east, north],
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {
            "datetime": "2026-12-25T00:00:00Z",
            "description": "Synthetic two-chip water segmentation fixture",
            "label:type": "vector",
            "label:properties": ["class"],
            "label:tasks": ["segmentation"],
            "label:classes": [{"name": "class", "classes": ["water", "non-water"]}],
            "label:description": "Synthetic water and non-water polygons",
            "keywords": ["water"],
            "fair:user_id": "test",
            "version": "1",
            "deprecated": False,
            "providers": [{"name": "C-Earth Intelligence", "roles": ["producer"]}],
        },
        "assets": {
            "chips-image": {"href": str(folder.resolve()), "type": "image/tiff", "roles": ["data"]},
            "labels": {"href": str(labels_dir.resolve()), "type": "application/geo+json", "roles": ["labels"]},
        },
        "links": [],
    }
    item_path = root / "stac-item.json"
    item_path.write_text(json.dumps(item))
    return {"chips": folder, "labels": labels_dir, "dataset_stac_item": item_path}


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory):
    # The step tests call the entrypoints directly with an input mapping and label path.
    data = create_toy_data(tmp_path_factory.mktemp("floodlens"))
    return {"image": str(data["chips"])}, str(data["labels"] / "labels.geojson")
