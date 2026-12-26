import io
import itertools
import json
import logging
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

from upath import UPath

logger = logging.getLogger(__name__)

LABELS_LAYER = "labels"
LABELS_PARQUET = "labels.parquet"
TILES_PARQUET = "tiles.parquet"
IMAGERY_PMTILES = "imagery.pmtiles"
IMAGERY_COG = "imagery.tif"
LABELS_PMTILES = "labels.pmtiles"
THUMBNAIL = "thumbnail.webp"
THUMBNAIL_TILES = (3, 2)
THUMBNAIL_WIDTH = 768
THUMBNAIL_COLOUR = (214, 63, 64)
IMAGERY_QUALITIES: dict[str, int | None] = {"lossless": None, "high": 90, "medium": 80}
DEFAULT_IMAGERY_QUALITY = "high"
IMAGERY_FORMATS = ("pmtiles", "cog")
DEFAULT_IMAGERY_FORMAT = "pmtiles"
# A TIFF header lists every tile of its grid, empty ones too, so far-apart chips make it very large.
MAX_COG_GRID_TILES = 4_000_000
TIFF_WEBP = 50001
WEB_MERCATOR_GEO_KEYS = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857)

Chips = dict[str, Path | UPath]
Bounds = tuple[float, float, float, float]


def index_chips(chip_paths: Iterable[Path | UPath]) -> Chips:
    """One `.tif` chip per chip id (its file stem); the first path wins a shared id."""
    chips: Chips = {}
    for chip in chip_paths:
        if chip.suffix.lower() in {".tif", ".tiff"}:
            chips.setdefault(chip.stem, chip)
    if not chips:
        raise ValueError("No .tif chips found")
    return chips


def collect_chips(chips_dirs: Iterable[UPath]) -> Chips:
    return index_chips(chip for chips_dir in chips_dirs for chip in chips_dir.iterdir())


@contextmanager
def _local_chip(chip: Path | UPath) -> Iterator[Path]:
    # geomltoolkits georeferences JPEG chips in a GDAL .aux.xml sidecar, found only beside the opened file.
    if isinstance(chip, Path):
        yield chip
        return
    with tempfile.TemporaryDirectory(prefix="fair-chip-") as tmp:
        chip.fs.get(f"{chip.path}*", f"{tmp}/")
        yield Path(tmp) / chip.name


def first_chip_width(chips_href: str) -> int:
    import rasterio

    chips = collect_chips([UPath(chips_href)])
    with _local_chip(chips[min(chips)]) as path, rasterio.open(path) as src:
        return src.width


def chip_bounds(chips: Chips) -> dict[str, Bounds]:
    import rasterio
    from rasterio.warp import transform_bounds

    bounds = {}
    # With AWS keys in the environment, each rasterio.open outside an Env creates its own boto3 session.
    with rasterio.Env.from_defaults():
        for chip_id, chip in chips.items():
            with _local_chip(chip) as path, rasterio.open(path) as src:
                if src.crs is None:
                    raise ValueError(f"Chip {chip.name} is not georeferenced")
                bounds[chip_id] = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    return bounds


def grid_tile(bounds: Bounds) -> Any:
    """The web-mercator `mercantile.Tile` that EPSG:4326 `bounds` cover exactly, else None."""
    import mercantile

    west, south, east, north = bounds
    inset = (east - west) * 1e-3
    tile = mercantile.bounding_tile(west + inset, south + inset, east - inset, north - inset)
    return tile if all(abs(a - b) <= inset for a, b in zip(bounds, mercantile.bounds(tile), strict=True)) else None


def grid_tiles(bounds: dict[Any, Bounds]) -> dict[Any, Any] | None:
    """Each key by its `mercantile.Tile` if every bounds is a distinct web-mercator tile at one zoom, else None."""
    tiles = {grid_tile(value): key for key, value in bounds.items()}
    if None in tiles or len(tiles) != len(bounds) or len({tile.z for tile in tiles}) != 1:
        return None
    return tiles


def _rgb8(chip: Path | UPath, extra_bands: bool = True) -> bool:
    import rasterio
    from rasterio.enums import ColorInterp

    with _local_chip(chip) as path, rasterio.open(path) as src:
        colours = sum(use != ColorInterp.alpha for use in src.colorinterp)
        return src.dtypes[0] == "uint8" and src.count >= 3 and (extra_bands or colours == 3)


def pmtiles_tile_id(tile: Any) -> int:
    from pmtiles.tile import zxy_to_tileid

    return zxy_to_tileid(tile.z, tile.x, tile.y)


def _chip_image(chip: Path | UPath) -> Any:
    import numpy as np
    import rasterio
    from PIL import Image

    with rasterio.MemoryFile(chip.read_bytes()) as memfile, memfile.open() as src:
        rgb, mask = np.moveaxis(src.read([1, 2, 3]), 0, -1), src.dataset_mask()
    return Image.fromarray(rgb if mask.all() else np.dstack([rgb, mask]))


def _encode_webp(image: Any, quality: int | None) -> bytes:
    out = io.BytesIO()
    options: dict[str, Any] = {"lossless": True} if quality is None else {"quality": quality}
    image.save(out, format="WEBP", **options)
    return out.getvalue()


def _overviews(
    tiles: dict[Any, Path | UPath], min_zoom: int, quality: int | None, spool: IO[bytes]
) -> dict[Any, tuple[int, int]]:
    import mercantile
    from PIL import Image

    zoom = next(iter(tiles)).z
    covered = {mercantile.parent(tile, zoom=level) for tile in tiles for level in range(min_zoom, zoom)}
    overviews: dict[Any, tuple[int, int]] = {}

    def render(tile: Any) -> Any:
        if tile.z == zoom:
            return _chip_image(tiles[tile]).convert("RGBA") if tile in tiles else None
        if tile not in covered:
            return None
        children = [(child, render(child)) for child in mercantile.children(tile)]
        size = next(image.width for _, image in children if image is not None)
        if any(image is not None and image.size != (size, size) for _, image in children):
            raise ValueError(f"Chips under {tile} differ in size; overviews need square chips of one size")
        canvas = Image.new("RGBA", (2 * size, 2 * size))
        for child, image in children:
            if image is not None:
                canvas.paste(image, ((child.x - 2 * tile.x) * size, (child.y - 2 * tile.y) * size))
        # Premultiplied alpha keeps the transparent quarters of a parent from darkening its edges.
        image = canvas.convert("RGBa").reduce(2).convert("RGBA")
        data = _encode_webp(image, quality)
        overviews[tile] = (spool.tell(), len(data))
        spool.write(data)
        return image

    for root in {mercantile.parent(tile, zoom=min_zoom) for tile in tiles}:
        render(root)
    return overviews


def write_imagery_pmtiles(
    tiles: dict[Any, Path | UPath],
    target: Path,
    quality: str = DEFAULT_IMAGERY_QUALITY,
    min_zoom: int | None = None,
) -> None:
    """Write the chips as WebP PMTiles, with overviews down to `min_zoom` when it is below the chips' zoom."""
    if quality not in IMAGERY_QUALITIES:
        raise ValueError(f"imagery quality must be one of {sorted(IMAGERY_QUALITIES)}, got {quality!r}")
    import mercantile
    from pmtiles.tile import Compression, TileType
    from pmtiles.writer import Writer

    ordered = sorted(tiles, key=pmtiles_tile_id)
    zoom = ordered[0].z
    west, north = mercantile.ul(min(tile.x for tile in ordered), min(tile.y for tile in ordered), zoom)
    east, south = mercantile.ul(max(tile.x for tile in ordered) + 1, max(tile.y for tile in ordered) + 1, zoom)
    webp_quality = IMAGERY_QUALITIES[quality]
    with target.open("wb") as handle, tempfile.TemporaryFile() as spool:
        overviews = _overviews(tiles, min_zoom, webp_quality, spool) if min_zoom is not None and min_zoom < zoom else {}
        writer = Writer(handle)
        for tile in sorted([*overviews, *ordered], key=pmtiles_tile_id):
            if tile in overviews:
                offset, length = overviews[tile]
                spool.seek(offset)
                data = spool.read(length)
            else:
                data = _encode_webp(_chip_image(tiles[tile]), webp_quality)
            writer.write_tile(pmtiles_tile_id(tile), data)
        header = {"tile_type": TileType.WEBP, "tile_compression": Compression.NONE, "center_zoom": zoom}
        corners = {"min_lon_e7": west, "min_lat_e7": south, "max_lon_e7": east, "max_lat_e7": north}
        writer.finalize(
            header | {key: int(value * 1e7) for key, value in corners.items()}, {"zoom": zoom, "tiles": len(ordered)}
        )


def write_imagery_cog(tiles: dict[Any, Path | UPath], target: Path, quality: str = DEFAULT_IMAGERY_QUALITY) -> None:
    """Write the 8-bit RGB chips as one Cloud Optimized GeoTIFF of WebP tiles, transparent where there is no imagery."""
    if quality not in IMAGERY_QUALITIES:
        raise ValueError(f"imagery quality must be one of {sorted(IMAGERY_QUALITIES)}, got {quality!r}")
    import mercantile
    from tifffile import TiffFile, TiffWriter

    span = max(max(axis) - min(axis) + 1 for axis in ([t.x for t in tiles], [t.y for t in tiles]))
    levels = max(span.bit_length() - 3, 1)
    zoom = next(iter(tiles)).z
    # Overviews must line up with the TIFF's tiles, so the grid is padded to whole tiles of the smallest one.
    top = {mercantile.parent(tile, zoom=zoom - levels) for tile in tiles}
    west, north = min(tile.x for tile in top), min(tile.y for tile in top)
    columns, rows = max(tile.x for tile in top) - west + 1, max(tile.y for tile in top) - north + 1
    if rows * columns << 2 * levels > MAX_COG_GRID_TILES:
        raise ValueError(
            f"The COG would need a grid of {columns << levels} x {rows << levels} tiles, too sparse for one file; "
            "use PMTiles imagery instead"
        )
    size = _chip_image(next(iter(tiles.values()))).width
    if size % 16:
        raise ValueError(f"A COG needs chips with a width divisible by 16, got {size} pixels")
    with tempfile.TemporaryFile() as spool, target.open("w+b") as cog:
        encoded = _overviews(tiles, zoom - levels, IMAGERY_QUALITIES[quality], spool)
        for tile, chip in tiles.items():
            image = _chip_image(chip)
            if image.size != (size, size):
                raise ValueError(f"Chip {chip.name} differs in size; a COG needs square chips of one size")
            data = _encode_webp(image, IMAGERY_QUALITIES[quality])
            encoded[tile] = (spool.tell(), len(data))
            spool.write(data)
        bounds = mercantile.xy_bounds(mercantile.Tile(west, north, zoom - levels))
        pixel = (bounds.right - bounds.left) / (size << levels)
        georeference = [
            (33550, "d", 3, (pixel, pixel, 0), True),
            (33922, "d", 6, (0, 0, 0, bounds.left, bounds.top, 0), True),
            (34735, "H", len(WEB_MERCATOR_GEO_KEYS), WEB_MERCATOR_GEO_KEYS, True),
        ]
        with TiffWriter(cog, bigtiff=True) as tiff:
            for level in range(levels, -1, -1):
                tiff.write(
                    itertools.repeat(b""),
                    shape=((rows << level) * size, (columns << level) * size, 4),
                    dtype="uint8",
                    tile=(size, size),
                    photometric="rgb",
                    extrasamples=["unassalpha"],
                    compression="deflate",
                    subfiletype=int(level < levels),
                    extratags=georeference if level == levels else (),
                    metadata=None,
                )
        end = cog.seek(0, io.SEEK_END)
        ordered = sorted(encoded, key=lambda tile: (tile.z, tile.y, tile.x))
        cog.seek(0)
        with TiffFile(cog, mode="r+") as tiff:
            for level, page in enumerate(reversed([page.aspage() for page in tiff.pages])):
                offsets, lengths = ([0] * (rows * columns << 2 * level) for _ in range(2))
                for tile in ordered:
                    if tile.z == zoom - levels + level:
                        at = (tile.y - (north << level)) * (columns << level) + tile.x - (west << level)
                        offsets[at], lengths[at] = end, encoded[tile][1]
                        end += lengths[at]
                # The tiles are WebP from Pillow; tifffile itself needs the imagecodecs package to write that tag.
                page.tags["Compression"].overwrite(TIFF_WEBP)
                page.tags["TileOffsets"].overwrite(offsets)
                page.tags["TileByteCounts"].overwrite(lengths)
        cog.seek(0, io.SEEK_END)
        for tile in ordered:
            offset, length = encoded[tile]
            spool.seek(offset)
            cog.write(spool.read(length))


def write_labels_parquet(features: list[dict[str, Any]], properties: list[str], target: Path) -> None:
    """Write the labels as GeoParquet 1.1 (bbox column, zstd, Hilbert-sorted), keeping `properties` as strings."""
    import geopandas as gpd
    import pandas as pd

    frame = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326", columns=["geometry"])
    for name in properties:
        values = (feature["properties"].get(name) for feature in features)
        frame[name] = pd.array([None if value is None else str(value) for value in values], dtype="string")
    frame = frame.iloc[frame.geometry.hilbert_distance().argsort()]
    # Settings from https://github.com/opengeospatial/geoparquet/blob/v2.0.0/format-specs/distributing-geoparquet.md
    frame.to_parquet(
        target,
        index=False,
        schema_version="1.1.0",
        write_covering_bbox=True,
        compression="zstd",
        compression_level=15,
        row_group_size=100_000,
    )


def read_labels(data: bytes, area: Any, class_properties: list[str]) -> Any:
    """GeoParquet or GeoJSON labels intersecting `area`, in EPSG:4326, with those of `class_properties` they carry."""
    import geopandas as gpd

    if data[:4] == b"PAR1":
        frame = gpd.read_parquet(io.BytesIO(data))
    else:
        # Parsed with json, not GDAL, which also opens VRT files that read other files on the server.
        try:
            collection = json.loads(data)
        except (ValueError, RecursionError) as error:
            raise ValueError(f"labels are neither GeoParquet nor GeoJSON: {error}") from error
        if not isinstance(collection, dict) or not isinstance(collection.get("features"), list):
            raise ValueError("labels must be a GeoJSON FeatureCollection")
        frame = gpd.GeoDataFrame.from_features(collection["features"], crs="EPSG:4326")
    columns = [name for name in class_properties if name in frame.columns]
    if not columns:
        raise ValueError(f"labels have none of the columns {class_properties}")
    frame = frame.to_crs("EPSG:4326")
    return frame.loc[frame.intersects(area), [*columns, frame.geometry.name]]


def read_tile_ids(tiles_parquet: UPath) -> list[int]:
    """The sorted PMTiles tile ids of a bundle's chips; fails unless they are web-mercator tiles at one zoom."""
    import geopandas as gpd

    frame = gpd.read_parquet(tiles_parquet.path, filesystem=tiles_parquet.fs, columns=["geometry"])
    tiles = grid_tiles(dict(enumerate(frame.geometry.bounds.itertuples(index=False))))
    if tiles is None:
        raise ValueError(f"{tiles_parquet}: the chips are not distinct web-mercator tiles at one zoom")
    return sorted(pmtiles_tile_id(tile) for tile in tiles)


def write_tiles_parquet(
    chips: Chips, bounds: dict[str, Bounds], labels: Path, class_properties: list[str], target: Path
) -> None:
    """Write one row per chip, Hilbert-sorted, with `class_counts` keyed `property=value`."""
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    from shapely.geometry import box

    frame = gpd.GeoDataFrame({"chip_id": list(chips)}, geometry=[box(*bounds[chip]) for chip in chips], crs="EPSG:4326")
    frame = frame.iloc[frame.geometry.hilbert_distance().argsort()].reset_index(drop=True)
    label_frame = gpd.read_parquet(labels, columns=["geometry", *class_properties])
    chip_rows, label_rows = label_frame.sindex.query(frame.geometry, predicate="intersects")
    keys = [
        pd.Series(label_frame[name].to_numpy()[label_rows], index=chip_rows).dropna().astype(str).radd(f"{name}=")
        for name in class_properties
    ]
    classes = pd.concat(keys).groupby(level=0).agg(_class_counts)
    frame["num_features"] = np.bincount(chip_rows, minlength=len(frame))
    frame["class_counts"] = classes.reindex(range(len(frame)), fill_value="{}").to_numpy()
    frame = frame[["chip_id", "num_features", "class_counts", "geometry"]]
    frame.to_parquet(
        target, index=False, schema_version="1.1.0", write_covering_bbox=True, compression="zstd", compression_level=15
    )


def _class_counts(values: Any) -> str:
    return json.dumps(dict(sorted(Counter(str(value) for value in values.dropna()).items())))


def write_labels_pmtiles(labels: Iterable[Path], zoom: int | None, target: Path, min_zoom: int | None = None) -> None:
    """Merge EPSG:4326 label files into one `labels` layer from `min_zoom` to `zoom` (None: tippecanoe picks)."""
    import geopandas as gpd
    import pandas as pd

    frames = [gpd.read_parquet(path) if Path(path).suffix == ".parquet" else gpd.read_file(path) for path in labels]
    merged = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
    merged = merged[merged.geometry.notna() & ~merged.geometry.is_empty]
    zooms = ["-zg"] if zoom is None else ["-z", str(zoom), "-Z", str(zoom if min_zoom is None else min(min_zoom, zoom))]
    with tempfile.TemporaryDirectory(prefix="fair-labels-") as tmp:
        source = Path(tmp) / "labels.fgb"
        merged.to_file(source, driver="FlatGeobuf")
        flags = ["-l", LABELS_LAYER, "--force", "--no-tile-size-limit", "--no-feature-limit", *zooms]
        try:
            subprocess.run(["tippecanoe", "-o", str(target), *flags, str(source)], check=True, capture_output=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"tippecanoe failed: {error.stderr.decode()[-2000:]}") from error


def write_thumbnail(tiles: dict[Any, Path | UPath], labels: Path, target: Path) -> None:
    """Draw the labels on the block of chips that shows the most of both, as a WebP picture."""
    import geopandas as gpd
    import mercantile
    import numpy as np
    from PIL import Image, ImageDraw
    from shapely.geometry import box

    columns, rows = THUMBNAIL_TILES
    frame = gpd.read_parquet(labels, columns=["geometry"])
    grid = list(tiles)
    found, _ = frame.sindex.query([box(*mercantile.bounds(tile)) for tile in grid], predicate="intersects")
    counts = dict(zip(grid, np.bincount(found, minlength=len(grid)).tolist(), strict=True))

    def block(centre: Any) -> list[Any]:
        left, top = centre.x - columns // 2, centre.y - rows // 2
        return [mercantile.Tile(left + i, top + j, centre.z) for j in range(rows) for i in range(columns)]

    def score(centre: Any) -> int:
        present = [tile for tile in block(centre) if tile in tiles]
        return len(present) * sum(counts[tile] for tile in present)

    shown = block(max(sorted(grid), key=score))
    size = 2 * THUMBNAIL_WIDTH // columns  # drawn at twice the size, so the labels get smooth edges
    canvas = Image.new("RGB", (columns * size, rows * size), "#f0efef")
    for tile in shown:
        if tile in tiles:
            chip = _chip_image(tiles[tile]).convert("RGBA").resize((size, size))
            canvas.paste(chip, ((tile.x - shown[0].x) * size, (tile.y - shown[0].y) * size), chip)

    west, _, _, north = mercantile.xy_bounds(shown[0])
    east = mercantile.xy_bounds(shown[-1]).right
    scale = canvas.width / (east - west)
    first, last = mercantile.bounds(shown[0]), mercantile.bounds(shown[-1])
    area = (first.west, last.south, last.east, first.north)
    seen = frame.clip(area).to_crs("EPSG:3857").geometry.force_2d().explode()
    width, radius = 4, 12
    layer = Image.new("RGBA", canvas.size)
    draw = ImageDraw.Draw(layer)
    for shape in seen.affine_transform([scale, 0, 0, -scale, -west * scale, north * scale]):
        if shape.geom_type == "Polygon":
            draw.polygon(list(shape.exterior.coords), (*THUMBNAIL_COLOUR, 77), THUMBNAIL_COLOUR, width)
        elif shape.geom_type == "Point":
            draw.circle((shape.x, shape.y), radius, (*THUMBNAIL_COLOUR, 153), "white", width)
        else:
            draw.line(list(shape.coords), THUMBNAIL_COLOUR, width)
    canvas.paste(layer, (0, 0), layer)
    canvas.thumbnail((THUMBNAIL_WIDTH, THUMBNAIL_WIDTH))
    target.write_bytes(_encode_webp(canvas, 80))


def write_bundle(
    chips_by_input: dict[str, Chips],
    features: list[dict[str, Any]],
    properties: list[str],
    out_dir: Path,
    imagery_quality: str = DEFAULT_IMAGERY_QUALITY,
    min_zoom: int | None = None,
    imagery_format: str = DEFAULT_IMAGERY_FORMAT,
) -> dict[str, Path]:
    """Write the labels, tile index, thumbnail and imagery PMTiles of each tile-grid input; `cog` adds a COG of each."""
    import rasterio

    if imagery_format not in IMAGERY_FORMATS:
        raise ValueError(f"imagery format must be one of {IMAGERY_FORMATS}, got {imagery_format!r}")
    paths = {
        "labels_parquet": out_dir / LABELS_PARQUET,
        "tiles_parquet": out_dir / TILES_PARQUET,
        "labels_pmtiles": out_dir / LABELS_PMTILES,
    }
    write_labels_parquet(features, properties, paths["labels_parquet"])
    zoom = None
    with rasterio.Env.from_defaults():
        for index, (name, chips) in enumerate(chips_by_input.items()):
            bounds = chip_bounds(chips)
            tiles = grid_tiles(bounds)
            if index == 0:
                write_tiles_parquet(chips, bounds, paths["labels_parquet"], properties, paths["tiles_parquet"])
                zoom = next(iter(tiles)).z if tiles else None
            single = len(chips_by_input) == 1
            if imagery_format == "cog":
                if tiles is None or not all(_rgb8(chip, extra_bands=False) for chip in chips.values()):
                    raise ValueError(
                        f"Input {name}: a COG needs 8-bit RGB chips that are distinct web-mercator tiles at one zoom"
                    )
                key = "imagery" if single else f"imagery_{name}"
                paths[key] = out_dir / (IMAGERY_COG if single else f"imagery-{name}.tif")
                write_imagery_cog(
                    {tile: chips[chip_id] for tile, chip_id in tiles.items()}, paths[key], imagery_quality
                )
            if tiles is None or not all(_rgb8(chip) for chip in chips.values()):
                logger.warning(
                    "Input %s: chips are not distinct 8-bit RGB web-mercator tiles at one zoom; "
                    "skipping imagery PMTiles",
                    name,
                )
                continue
            key = "imagery_pmtiles" if single else f"imagery_pmtiles_{name}"
            paths[key] = out_dir / (IMAGERY_PMTILES if single else f"imagery-{name}.pmtiles")
            write_imagery_pmtiles(
                {tile: chips[chip_id] for tile, chip_id in tiles.items()}, paths[key], imagery_quality, min_zoom
            )
            if index == 0:
                paths["thumbnail"] = out_dir / THUMBNAIL
                write_thumbnail(
                    {tile: chips[chip_id] for tile, chip_id in tiles.items()},
                    paths["labels_parquet"],
                    paths["thumbnail"],
                )
    write_labels_pmtiles([paths["labels_parquet"]], zoom, paths["labels_pmtiles"], min_zoom)
    return paths
