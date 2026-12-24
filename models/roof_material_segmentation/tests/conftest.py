"""Small deterministic georeferenced datasets."""

import json
import os
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin
from shapely.geometry import box, mapping


@pytest.fixture(scope="session", autouse=True)
def small_cpu_thread_pool() -> None:
    """Avoid oversubscribing CPUs for tiny windows."""
    torch.set_num_threads(2)
    os.environ["FAIR_KNATIVE_ONNX_THREADS"] = "2"


def create_toy_data(root: Path) -> dict[str, Any]:
    """Write three RGB chips, roof labels and non-personal footprints."""
    chips = root / "chips"
    chips.mkdir(parents=True, exist_ok=True)
    labels = root / "labels.geojson"
    footprints = root / "footprints.geojson"
    geometries = []
    for index in range(3):
        x = index * 25.6
        with rasterio.open(
            chips / f"OAM-{(0, 1, 4)[index]}-0-20.tif",
            "w",
            driver="GTiff",
            width=256,
            height=256,
            count=3,
            dtype="uint8",
            crs="EPSG:3857",
            transform=from_origin(x, 25.6, 0.1, 0.1),
        ) as image:
            image.write(np.full((3, 256, 256), index * 50, dtype=np.uint8))
        geometries.append(box(x + 2, 2, x + 12, 12))
    gpd.GeoDataFrame(
        {"class": [1, 2, 3], "roof_material": ["cgi", "concrete", "tile"]}, geometry=geometries, crs=3857
    ).to_file(labels)
    gpd.GeoDataFrame({"build_id": [1, 2, 3]}, geometry=geometries, crs=3857).to_file(footprints)
    geometry = gpd.GeoSeries([box(0, 0, 76.8, 25.6)], crs=3857).to_crs(4326).iloc[0]
    item = {
        "type": "Feature",
        "stac_version": "1.1.0",
        "id": "toy-roof-type",
        "geometry": mapping(geometry),
        "bbox": list(geometry.bounds),
        "stac_extensions": [
            "https://stac-extensions.github.io/label/v1.0.1/schema.json",
            "https://hotosm.github.io/fAIr-models/schemas/v1.0.0/dataset/schema.json",
        ],
        "properties": {
            "datetime": "2026-12-11T00:00:00Z",
            "title": "Synthetic roof material chips",
            "description": "Three synthetic RGB chips with roof material labels, spanning two spatial blocks.",
            "label:type": "vector",
            "label:tasks": ["segmentation"],
            "label:properties": ["roof_material"],
            "label:classes": [{"name": "roof_material", "classes": ["cgi", "concrete", "tile"]}],
            "label:description": "Synthetic roof material polygons",
            "keywords": ["roof"],
            "fair:user_id": "test",
            "version": "1",
            "deprecated": False,
            "license": "CC0-1.0",
            "providers": [{"name": "Synthetic test fixture", "roles": ["producer"]}],
        },
        "assets": {
            "chips-image": {"href": str(chips), "type": "image/tiff", "roles": ["data"]},
            "labels": {"href": str(labels), "type": "application/geo+json", "roles": ["labels"]},
        },
        "links": [],
    }
    stac_path = root / "dataset-stac-item.json"
    stac_path.write_text(json.dumps(item))
    return {"chips": str(chips), "labels": str(labels), "dataset_stac_item": stac_path, "footprints": str(footprints)}


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Create the toy dataset once per test session."""
    return create_toy_data(tmp_path_factory.mktemp("toy_roof_v2"))
