import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import mercantile
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds
from shapely.affinity import scale
from shapely.geometry import box, mapping

from models.aedetr_mosquito_breeding_sites.predict import CLASS_NAMES, RESOLUTION

CHIP_SIZE = 256
# Two tiles near Banepa in each of four neighboring 4 x 4 tile blocks of split_dataset.
TILES = [mercantile.Tile(x, y, 19) for x in range(386684, 386700, 4) for y in (220240, 220241)]


def create_toy_data(root: Path) -> dict[str, Path]:
    chips_dir = root / "chips"
    labels_dir = root / "labels"
    chips_dir.mkdir()
    labels_dir.mkdir()

    # Every chip is black with a white square in the middle, which is its label.
    pixels = np.zeros((3, CHIP_SIZE, CHIP_SIZE), dtype=np.uint8)
    pixels[:, 96:160, 96:160] = 255
    squares = []
    for tile in TILES:
        extent = mercantile.xy_bounds(tile)
        with rasterio.open(
            chips_dir / f"OAM-{tile.x}-{tile.y}-{tile.z}.tif",
            "w",
            driver="GTiff",
            width=CHIP_SIZE,
            height=CHIP_SIZE,
            count=3,
            dtype="uint8",
            crs="EPSG:3857",
            transform=from_bounds(extent.left, extent.bottom, extent.right, extent.top, CHIP_SIZE, CHIP_SIZE),
        ) as dst:
            dst.write(pixels)

        squares.append(scale(box(*extent), 0.25, 0.25))

    class_ids = [i % len(CLASS_NAMES) for i in range(len(TILES))]
    labels = {"class": [CLASS_NAMES[i] for i in class_ids], "label": class_ids}
    gpd.GeoDataFrame(labels, geometry=squares, crs=3857).to_crs(4326).to_file(labels_dir / "labels.geojson")

    stac_path = root / "dataset-stac-item.json"
    stac_path.write_text(json.dumps(_build_dataset_stac_item(chips_dir, labels_dir), indent=2))
    return {"chips": chips_dir, "labels": labels_dir, "dataset_stac_item": stac_path}


def _build_dataset_stac_item(chips_dir: Path, labels_dir: Path) -> dict[str, Any]:
    bbox = gpd.GeoSeries([box(*mercantile.bounds(tile)) for tile in TILES]).total_bounds.tolist()
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": ["https://stac-extensions.github.io/label/v1.0.1/schema.json"],
        "id": "toy-mosquito-breeding-sites",
        "geometry": mapping(box(*bbox)),
        "bbox": bbox,
        "properties": {
            "datetime": "2026-12-28T00:00:00Z",
            "description": "Toy mosquito breeding site dataset",
            "label:type": "vector",
            "label:tasks": ["detection"],
            "label:properties": ["class"],
            "label:classes": [{"name": "class", "classes": list(CLASS_NAMES)}],
            "label:description": "One box per chip",
            "keywords": ["mosquito-breeding-site"],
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
    return create_toy_data(tmp_path_factory.mktemp("toy_mosquito_breeding_sites"))


@pytest.fixture(scope="session")
def pretrained_weights(tmp_path_factory: pytest.TempPathFactory) -> str:
    """An untrained RF-DETR Medium in the format of its own checkpoints."""
    import torch
    from rfdetr import RFDETRMedium

    path = tmp_path_factory.mktemp("weights") / "untrained.pth"
    model = RFDETRMedium(pretrain_weights=None, num_classes=len(CLASS_NAMES), resolution=RESOLUTION)
    torch.save({"model": model.model.model.state_dict(), "args": {}}, path)
    return str(path)
