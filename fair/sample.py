"""A model's sample dataset as one Cloud Optimized GeoTIFF per input and GeoParquet labels."""

import json
import math
import shutil
from pathlib import Path

from fair.bundle import LABELS_PARQUET, chip_bounds, grid_tiles, index_chips, write_labels_parquet
from fair.stac.inputs import IMAGE_INPUT, INPUT_CHIPS_ASSET_PREFIX, SINGLE_CHIPS_ASSET

COG_TYPE = "image/tiff; application=geotiff; profile=cloud-optimized"
CHIPS_TYPE = "image/tiff; application=geotiff"
PARQUET_TYPE = "application/vnd.apache.parquet"
GEOJSON_TYPE = "application/geo+json"
LABELS_GEOJSON = "labels/labels.geojson"


def _chips_asset(key: str) -> bool:
    return key == SINGLE_CHIPS_ASSET or key.startswith(INPUT_CHIPS_ASSET_PREFIX)


def _write_cog(chips_dir: Path, target: Path) -> None:
    import mercantile
    import numpy as np
    import rasterio
    from rasterio.shutil import copy
    from rasterio.transform import from_bounds

    tiles = grid_tiles(chip_bounds(index_chips(chips_dir.glob("*.tif"))))
    if tiles is None:
        raise ValueError(f"chips in {chips_dir} are not distinct web-mercator tiles at one zoom")
    xs, ys, zoom = [t.x for t in tiles], [t.y for t in tiles], next(iter(tiles)).z
    columns, rows = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
    if columns * rows != len(tiles):
        raise ValueError(f"chips in {chips_dir} do not fill a {columns} x {rows} tile rectangle")
    with rasterio.open(chips_dir / f"{next(iter(tiles.values()))}.tif") as first:
        size, count, dtype = first.width, first.count, first.dtypes[0]
    mosaic = np.zeros((count, rows * size, columns * size), dtype=dtype)
    for tile, chip_id in tiles.items():
        with rasterio.open(chips_dir / f"{chip_id}.tif") as chip:
            row, column = (tile.y - min(ys)) * size, (tile.x - min(xs)) * size
            mosaic[:, row : row + size, column : column + size] = chip.read()
    if dtype == "uint8" and count == 4 and (mosaic[3] == 255).all():
        mosaic, count = mosaic[:3], 3
    west, _, _, north = mercantile.xy_bounds(mercantile.Tile(x=min(xs), y=min(ys), z=zoom))
    _, south, east, _ = mercantile.xy_bounds(mercantile.Tile(x=max(xs), y=max(ys), z=zoom))
    profile = {
        "driver": "GTiff",
        "width": columns * size,
        "height": rows * size,
        "count": count,
        "dtype": dtype,
        "crs": "EPSG:3857",
        "transform": from_bounds(west, south, east, north, columns * size, rows * size),
    }
    # One COG block per chip, so unpacking reads the chip size back from the block shape.
    # A 4-band Byte GTiff is written as RGBA, so WebP would treat NIR as alpha: https://gdal.org/en/stable/drivers/raster/gtiff.html
    webp = dtype == "uint8" and count == 3
    options = {"compress": "WEBP", "quality": 90} if webp else {"compress": "ZSTD", "predictor": 2}
    with rasterio.MemoryFile() as memory, memory.open(**profile) as source:
        source.write(mosaic)
        copy(source, target, driver="COG", blocksize=size, overviews="NONE", **options)


def _write_parquet(labels: Path, label_properties: list[str], target: Path) -> None:
    features = json.loads(labels.read_text())["features"]
    others = sorted({name for feature in features for name in feature["properties"]} - set(label_properties))
    # Other properties, such as OSM `tags`, go in as JSON text so their structure survives.
    encoded = [
        feature
        | {
            "properties": {
                name: value if name in label_properties else json.dumps(value)
                for name, value in feature["properties"].items()
            }
        }
        for feature in features
    ]
    write_labels_parquet(encoded, [*label_properties, *others], target)


def pack_sample(item_path: Path) -> None:
    """Replace a sample's chip folders with one COG per input and its GeoJSON labels with GeoParquet."""
    item = json.loads(item_path.read_text())
    root = item_path.parent
    packed = []
    for key, asset in item["assets"].items():
        source = root / asset["href"]
        if key == "labels":
            _write_parquet(source, item["properties"]["label:properties"], root / LABELS_PARQUET)
            asset.update(href=LABELS_PARQUET, type=PARQUET_TYPE)
        elif _chips_asset(key):
            name = IMAGE_INPUT if key == SINGLE_CHIPS_ASSET else key.removeprefix(INPUT_CHIPS_ASSET_PREFIX)
            _write_cog(source, root / f"{name}.tif")
            asset.update(href=f"{name}.tif", type=COG_TYPE)
        else:
            continue
        packed.append(source)
    for source in packed:
        if source.is_dir():
            shutil.rmtree(source)
        else:
            source.unlink()
            if not any(source.parent.iterdir()):
                source.parent.rmdir()
    item_path.write_text(json.dumps(item, indent=2) + "\n")


def _write_chips(cog: Path, target: Path) -> None:
    import mercantile
    import rasterio
    from rasterio.transform import from_bounds

    target.mkdir(parents=True)
    with rasterio.open(cog) as source:
        if source.crs != "EPSG:3857":
            raise ValueError(f"{cog} is in {source.crs}; a packed sample is in EPSG:3857")
        size = source.block_shapes[0][0]
        zoom = round(math.log2(mercantile.CE / (source.res[0] * size)))
        west, north = source.transform * (0, 0)
        corner = mercantile.lnglat(west + source.res[0] / 2, north - source.res[1] / 2)
        first = mercantile.tile(corner.lng, corner.lat, zoom)
        profile = {"driver": "GTiff", "width": size, "height": size, "count": source.count, "dtype": source.dtypes[0]}
        for row in range(source.height // size):
            for column in range(source.width // size):
                tile = mercantile.Tile(x=first.x + column, y=first.y + row, z=zoom)
                pixels = source.read(window=((row * size, (row + 1) * size), (column * size, (column + 1) * size)))
                bounds = mercantile.bounds(tile)
                transform = from_bounds(bounds.west, bounds.south, bounds.east, bounds.north, size, size)
                name = f"OAM-{tile.x}-{tile.y}-{tile.z}.tif"
                with rasterio.open(target / name, "w", crs="EPSG:4326", transform=transform, **profile) as chip:
                    chip.write(pixels)


def _write_geojson(parquet: Path, label_properties: list[str], target: Path) -> None:
    import geopandas as gpd

    collection = json.loads(gpd.read_parquet(parquet).to_json(drop_id=True))
    for feature in collection["features"]:
        properties = {}
        for name, value in feature["properties"].items():
            if value is None or name in label_properties:
                properties[name] = value
                continue
            try:
                properties[name] = json.loads(value)
            except json.JSONDecodeError as error:
                raise ValueError(f"{parquet} column {name} is not JSON text; list it in label:properties") from error
        feature["properties"] = {name: value for name, value in properties.items() if value is not None}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(collection))


def unpack_sample(item_path: Path, out_dir: Path) -> Path:
    """Write a packed sample under `out_dir` as chip folders and GeoJSON labels; return the path of its item copy."""
    item = json.loads(item_path.read_text())
    root = item_path.parent
    for key, asset in item["assets"].items():
        if key == "labels":
            _write_geojson(root / asset["href"], item["properties"]["label:properties"], out_dir / LABELS_GEOJSON)
            asset.update(href=LABELS_GEOJSON, type=GEOJSON_TYPE)
        elif _chips_asset(key):
            _write_chips(root / asset["href"], out_dir / key)
            asset.update(href=key, type=CHIPS_TYPE)
    unpacked = out_dir / "stac-item.json"
    unpacked.write_text(json.dumps(item, indent=2) + "\n")
    return unpacked
