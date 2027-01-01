import json
import math
from pathlib import Path

import geopandas as gpd
import rasterio
from rasterio.windows import Window

from fair.stac.label_classes import adapt_features


def prepare_sample(root, sample=None):
    root = Path(root)
    model_root = Path(__file__).resolve().parents[1]
    sample = Path(sample) if sample else model_root / "sample"
    item = json.loads((sample / "stac-item.json").read_text(encoding="utf-8"))
    chips, labels = root / "chips", root / "labels"
    chips.mkdir(parents=True, exist_ok=False)
    labels.mkdir()
    with rasterio.open(sample / item["assets"]["chips-image"]["href"]) as source:
        radius = 20037508.342789244
        zoom = round(math.log2(2 * radius / (abs(source.transform.a) * 256)))
        tile_size = 2 * radius / 2**zoom
        if source.crs.to_epsg() != 3857 or source.width % 256 or source.height % 256:
            raise ValueError("Sample must be a tile-aligned EPSG:3857 COG")
        x0 = round((source.bounds.left + radius) / tile_size)
        y0 = round((radius - source.bounds.top) / tile_size)
        for row in range(source.height // 256):
            for column in range(source.width // 256):
                window = Window.from_slices((row * 256, (row + 1) * 256), (column * 256, (column + 1) * 256))
                profile = {
                    "driver": "GTiff",
                    "width": 256,
                    "height": 256,
                    "count": 3,
                    "dtype": "uint8",
                    "crs": source.crs,
                    "transform": source.window_transform(window),
                    "compress": "deflate",
                }
                with rasterio.open(chips / f"OAM-{x0 + column}-{y0 + row}-{zoom}.tif", "w", **profile) as dest:
                    dest.write(source.read(window=window))
                    dest.write_mask(source.dataset_mask(window=window))
    frame = gpd.read_parquet(sample / item["assets"]["labels"]["href"]).to_crs(4326)
    collection = json.loads(frame.to_json())
    model = json.loads((model_root / "stac-item.json").read_text(encoding="utf-8"))
    collection["features"] = adapt_features(collection["features"], item["properties"], model["properties"])
    (labels / "labels.geojson").write_text(json.dumps(collection), encoding="utf-8")
    item["assets"]["chips-image"]["href"] = str(chips.resolve())
    item["assets"]["labels"].update(href=str((labels / "labels.geojson").resolve()), type="application/geo+json")
    stac_path = root / "dataset-stac-item.json"
    stac_path.write_text(json.dumps(item, indent=2), encoding="utf-8")
    return {
        "chips": chips,
        "labels": labels,
        "dataset_stac_item": stac_path,
        "predict_params": {
            "confidence_threshold": 0.0,
        },
    }
