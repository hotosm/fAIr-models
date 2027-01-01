"""Build an attributed, tile-aligned sample from adjacent OEM Chiang Mai scenes."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely import transform
from shapely.geometry import box, mapping, shape

from ..core.config import CLASS_NAMES, SCHEMA

ATTRIBUTION = "UR Field Lab Chiang Mai; OpenEarthMap project contributors"


def build(images, labels, output):
    images, labels = [Path(p) for p in images], [Path(p) for p in labels]
    if len(images) != len(labels) or not images:
        raise ValueError("Provide matching image and label paths")
    for image, label in zip(images, labels, strict=True):
        if image.name != label.name or not image.stem.startswith("chiangmai_"):
            raise ValueError("This attribution-specific builder accepts matched Chiang Mai scenes")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty output folder")
    output.mkdir(parents=True, exist_ok=True)
    zoom, columns, rows = 20, 23, 7
    bounds = []
    for image in images:
        with rasterio.open(image) as source:
            bounds.append(transform_bounds(source.crs, 3857, *source.bounds))
    cx = (min(b[0] for b in bounds) + max(b[2] for b in bounds)) / 2
    cy = (min(b[1] for b in bounds) + max(b[3] for b in bounds)) / 2
    radius = 20037508.342789244
    tile_size = 2 * radius / 2**zoom
    x0 = math.floor((cx + radius) / tile_size) - columns // 2
    y0 = math.floor((radius - cy) / tile_size) - rows // 2
    affine = from_origin(-radius + x0 * tile_size, radius - y0 * tile_size, tile_size / 256, tile_size / 256)
    height, width = rows * 256, columns * 256
    rgb = np.zeros((3, height, width), dtype=np.uint8)
    valid = np.zeros((height, width), dtype=np.uint8)
    owner = np.full((height, width), -1, dtype=np.int16)
    mapped = np.full((height, width), 255, dtype=np.uint8)
    provenance = []
    for index, (image, label) in enumerate(zip(images, labels, strict=True)):
        with rasterio.open(image) as source, rasterio.open(label) as reference:
            if (
                source.shape != reference.shape
                or source.crs != reference.crs
                or source.transform != reference.transform
                or source.count != 3
                or reference.count != 1
            ):
                raise ValueError(f"Image and label must be aligned RGB/mask pairs: {image.name}")
            projected = np.zeros_like(rgb)
            raw = np.zeros_like(mapped)
            coverage = np.zeros_like(valid)
            label_valid = np.zeros_like(valid)
            kwargs = dict(src_transform=source.transform, src_crs=source.crs, dst_transform=affine, dst_crs="EPSG:3857")
            for band in range(3):
                reproject(rasterio.band(source, band + 1), projected[band], resampling=Resampling.bilinear, **kwargs)
            reproject(source.dataset_mask(), coverage, resampling=Resampling.nearest, **kwargs)
            reproject(reference.read_masks(1), label_valid, resampling=Resampling.nearest, **kwargs)
            reproject(rasterio.band(reference, 1), raw, resampling=Resampling.nearest, **kwargs)
            selected = (coverage > 0) & (owner < 0)
            rgb[:, selected] = projected[:, selected]
            valid[selected] = 255
            owner[selected] = index
            for original, target in SCHEMA["raw_oem_to_target"].items():
                mapped[selected & (label_valid > 0) & (raw == int(original))] = target
            provenance.append(
                {
                    "image": image.name,
                    "label": label.name,
                    "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                    "label_sha256": hashlib.sha256(label.read_bytes()).hexdigest(),
                    "source_gsd_m": abs(source.transform.a),
                }
            )
    if not np.all(valid):
        raise ValueError("The source scenes do not cover the complete sample grid")
    with rasterio.open(
        output / "image.tif",
        "w",
        driver="COG",
        width=width,
        height=height,
        count=3,
        dtype="uint8",
        crs="EPSG:3857",
        transform=affine,
        compress="JPEG",
        quality=85,
        blocksize=256,
    ) as dst:
        dst.write(rgb)
        dst.write_mask(valid)
    to_lonlat = Transformer.from_crs(3857, 4326, always_xy=True).transform
    records = []
    # Keep source-scene boundaries so a label cannot silently span multiple surveys.
    for index in range(len(images)):
        for geometry, value in shapes(
            mapped, mask=(owner == index) & (mapped != 255), transform=affine, connectivity=4
        ):
            records.append(
                {"geometry": transform(shape(geometry), to_lonlat, interleaved=False), "class": CLASS_NAMES[int(value)]}
            )
    gpd.GeoDataFrame(records, crs="EPSG:4326").to_parquet(output / "labels.parquet", index=False)
    geometry = transform(box(*rasterio.transform.array_bounds(height, width, affine)), to_lonlat, interleaved=False)
    names = [CLASS_NAMES[int(value)] for value in sorted(np.unique(mapped[mapped != 255]))]
    item = {
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": [
            "https://stac-extensions.github.io/label/v1.0.1/schema.json",
            "https://stac-extensions.github.io/version/v1.2.0/schema.json",
            "https://hotosm.github.io/fAIr-models/schemas/v1.0.0/dataset/schema.json",
        ],
        "id": "open-ground-oem-chiangmai-sample",
        "geometry": mapping(geometry),
        "bbox": list(geometry.bounds),
        "properties": {
            "datetime": "2026-12-31T00:00:00Z",
            "title": "OpenEarthMap Chiang Mai sample",
            "description": "161 z20 chips from adjacent OEM Chiang Mai scenes for pipeline verification.",
            "label:type": "vector",
            "label:tasks": ["segmentation"],
            "label:classes": [{"name": "class", "classes": names}],
            "label:properties": ["class"],
            "label:description": (
                "OEM surface labels remapped and polygonized within each source scene; unmarked pixels are ignored."
            ),
            "keywords": ["open-ground", "semantic-segmentation", "polygon"],
            "fair:user_id": "open-ground",
            "fair:geometry_type": "polygon",
            "version": "2",
            "deprecated": False,
            "license": "CC-BY-4.0",
            "providers": [{"name": ATTRIBUTION, "roles": ["producer", "licensor"]}],
            "gsd": abs(affine.a),
        },
        "assets": {
            "chips-image": {
                "href": "image.tif",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                "roles": ["data"],
            },
            "labels": {"href": "labels.parquet", "type": "application/vnd.apache.parquet", "roles": ["labels"]},
        },
        "links": [
            {"rel": "source", "href": "https://open-earth-map.org/attribution.html", "title": ATTRIBUTION},
            {"rel": "license", "href": "https://creativecommons.org/licenses/by/4.0/"},
        ],
    }
    details = {
        "sources": provenance,
        "attribution": ATTRIBUTION,
        "license": "CC-BY-4.0",
        "tile_origin": [x0, y0, zoom],
        "tile_grid": [columns, rows],
        "imagery_resampling": "bilinear",
        "image_compression": "JPEG quality 85",
        "label_resampling": "nearest",
        "overlap_ownership": "first source with valid imagery",
        "label_mapping": SCHEMA["raw_oem_to_target"],
        "base_training_overlap": "All source scenes belong to the retained OEM training split",
    }
    for name, value in [("stac-item.json", item), ("provenance.json", details)]:
        (output / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    total = sum(p.stat().st_size for p in output.iterdir() if p.is_file())
    if total > 5 * 1024 * 1024:
        raise ValueError(f"Sample exceeds the 5 MiB limit: {total} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    build(args.images, args.labels, args.out)
