import io
import json
import os
import shutil
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import mercantile
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from PIL import Image
from pmtiles.reader import Reader
from pmtiles.tile import zxy_to_tileid
from rasterio.enums import Compression
from rasterio.transform import from_bounds, from_origin
from rio_cogeo.cogeo import cog_validate
from shapely import force_3d
from shapely.geometry import LineString, Point, box, mapping
from upath import UPath

from fair.bundle import (
    chip_bounds,
    collect_chips,
    first_chip_width,
    grid_tile,
    grid_tiles,
    index_chips,
    read_labels,
    read_tile_ids,
    write_bundle,
    write_imagery_cog,
    write_imagery_pmtiles,
    write_labels_parquet,
    write_labels_pmtiles,
    write_thumbnail,
    write_tiles_parquet,
)
from fair.stac.builders import add_bundle_links, build_dataset_item
from fair.stac.constants import TABLE_SCHEMA, WEB_MAP_LINKS_SCHEMA
from fair.stac.validators import validate_item

Z = 19
X, Y = 233651, 245320


def _geotiff(path: Path, crs: str, transform: rasterio.Affine, size: int = 64) -> np.ndarray:
    rng = np.random.default_rng(list(path.name.encode()))
    pixels = rng.integers(0, 255, size=(3, size, size), dtype=np.uint8)
    with rasterio.open(
        path, "w", driver="GTiff", width=size, height=size, count=3, dtype="uint8", crs=crs, transform=transform
    ) as chip:
        chip.write(pixels)
    return np.moveaxis(pixels, 0, -1)


def _transform(bounds: tuple[float, float, float, float], size: int) -> rasterio.Affine:
    west, south, east, north = bounds
    return from_bounds(west, south, east, north, size, size)


def _chip(folder: Path, x: int, y: int, z: int = Z, name: str | None = None) -> np.ndarray:
    path = folder / (name or f"OAM-{x}-{y}-{z}.tif")
    return _geotiff(path, "EPSG:3857", _transform(mercantile.xy_bounds(x, y, z), 64))


def _scene(folder: Path, name: str = "drone.tif") -> Path:
    west, _, _, north = mercantile.xy_bounds(X, Y, Z)
    _geotiff(folder / name, "EPSG:3857", from_origin(west + 7, north - 7, 0.5, 0.5), size=200)
    return folder / name


def _inside(x: int, y: int, value: str) -> dict:
    west, south, east, north = mercantile.bounds(x, y, Z)
    centre = Point((west + east) / 2, (south + north) / 2)
    return {"type": "Feature", "properties": {"class": value}, "geometry": mapping(centre.buffer(1e-6))}


AREA = box(*mercantile.bounds(X, Y, Z))


def test_labels_parquet_is_geoparquet_1_1_with_a_bbox_column_and_only_the_class(tmp_path: Path) -> None:
    target = tmp_path / "labels.parquet"
    feature = _inside(X, Y, "building")
    feature["properties"]["osm_id"] = 7

    write_labels_parquet([feature], ["class"], target)

    geo = json.loads(pq.read_schema(target).metadata[b"geo"])
    assert geo["version"] == "1.1.0"
    assert geo["columns"]["geometry"]["covering"]["bbox"]["xmin"] == ["bbox", "xmin"]
    assert sorted(pq.read_schema(target).names) == ["bbox", "class", "geometry"]
    assert pq.read_metadata(target).row_group(0).column(0).compression == "ZSTD"


@pytest.mark.parametrize("version", ["1.0.0", "1.1.0", "2.0.0"])
def test_reading_labels_keeps_only_features_in_the_area(
    tmp_path: Path, version: Literal["1.0.0", "1.1.0", "2.0.0"]
) -> None:
    target = tmp_path / "labels.parquet"
    frame = gpd.GeoDataFrame.from_features([_inside(X, Y, "near"), _inside(X + 50, Y, "far")], crs="EPSG:4326")
    frame.to_parquet(target, index=False, schema_version=version)

    found = read_labels(target.read_bytes(), AREA, ["class"])

    assert found["class"].tolist() == ["near"]
    assert list(found.columns) == ["class", "geometry"]


def test_reading_labels_keeps_the_class_columns_they_have() -> None:
    body = json.dumps({"features": [_inside(X, Y, "a")]}).encode()

    assert list(read_labels(body, AREA, ["building", "class"]).columns) == ["class", "geometry"]


def test_labels_in_another_crs_are_reprojected(tmp_path: Path) -> None:
    target = tmp_path / "labels.parquet"
    frame = gpd.GeoDataFrame.from_features([_inside(X, Y, "a")], crs="EPSG:4326").to_crs(3857)
    frame.rename_geometry("geom", inplace=True)
    frame.to_parquet(target)

    found = read_labels(target.read_bytes(), AREA, ["class"])

    assert found.crs == "EPSG:4326"
    assert found.geometry.iloc[0].within(AREA)


def test_a_features_list_without_a_type_is_read_too() -> None:
    body = json.dumps({"features": [_inside(X, Y, "a")]}).encode()

    assert read_labels(body, AREA, ["class"])["class"].tolist() == ["a"]


def test_geojson_labels_are_read_too(tmp_path: Path) -> None:
    target = tmp_path / "labels.geojson"
    target.write_text(json.dumps({"type": "FeatureCollection", "features": [_inside(X, Y, "a")]}))

    assert read_labels(target.read_bytes(), AREA, ["class"])["class"].tolist() == ["a"]


@pytest.mark.parametrize("suffix", ["parquet", "geojson"])
def test_reading_labels_without_the_class_fails(tmp_path: Path, suffix: str) -> None:
    target = tmp_path / f"labels.{suffix}"
    frame = gpd.GeoDataFrame.from_features([_inside(X, Y, "a")], crs="EPSG:4326")
    if suffix == "parquet":
        frame.to_parquet(target)
    else:
        frame.to_file(target, driver="GeoJSON")

    with pytest.raises(ValueError, match="'kind'"):
        read_labels(target.read_bytes(), AREA, ["kind"])


def test_reading_a_plain_parquet_file_fails_clearly(tmp_path: Path) -> None:
    target = tmp_path / "plain.parquet"
    pq.write_table(pa.table({"class": ["a"]}), target)

    with pytest.raises(ValueError, match="geo metadata"):
        read_labels(target.read_bytes(), AREA, ["class"])


def test_tiles_parquet_counts_the_features_on_each_tile(tmp_path: Path) -> None:
    chips_dir = tmp_path / "chips"
    chips_dir.mkdir()
    _chip(chips_dir, X, Y)
    _chip(chips_dir, X + 1, Y)
    labels = tmp_path / "labels.parquet"
    write_labels_parquet([_inside(X, Y, "tree"), _inside(X, Y, "tree"), _inside(X, Y, "tree_group")], ["class"], labels)
    chips = collect_chips([UPath(chips_dir)])

    write_tiles_parquet(chips, chip_bounds(chips), labels, ["class"], tmp_path / "tiles.parquet")

    rows = {row["chip_id"]: row for row in pq.read_table(tmp_path / "tiles.parquet").to_pylist()}
    assert rows[f"OAM-{X}-{Y}-{Z}"]["num_features"] == 3
    assert json.loads(rows[f"OAM-{X}-{Y}-{Z}"]["class_counts"]) == {"class=tree": 2, "class=tree_group": 1}
    assert (rows[f"OAM-{X + 1}-{Y}-{Z}"]["num_features"], rows[f"OAM-{X + 1}-{Y}-{Z}"]["class_counts"]) == (0, "{}")


@pytest.mark.parametrize(("quality", "exact"), [("lossless", True), ("high", False), ("medium", False)])
def test_imagery_pmtiles_keeps_every_pixel_only_when_lossless(tmp_path: Path, quality: str, exact: bool) -> None:
    chips_dir = tmp_path / "chips"
    chips_dir.mkdir()
    pixels = _chip(chips_dir, X, Y)
    chips = collect_chips([UPath(chips_dir)])
    tiles = grid_tiles(chip_bounds(chips))
    target = tmp_path / "imagery.pmtiles"

    assert tiles is not None
    write_imagery_pmtiles({tile: chips[chip_id] for tile, chip_id in tiles.items()}, target, quality)

    data = target.read_bytes()
    tile = Reader(lambda offset, length: data[offset : offset + length]).get(Z, X, Y)
    decoded = np.asarray(Image.open(io.BytesIO(tile)).convert("RGB"))
    assert np.array_equal(decoded, pixels) is exact


def _imagery(tmp_path: Path, chip_tiles: list[tuple[int, int]], min_zoom: int | None) -> tuple[Reader, dict]:
    chips_dir = tmp_path / "chips"
    chips_dir.mkdir()
    pixels = {(x, y): _chip(chips_dir, x, y, name=f"chip{'x' * i}.tif") for i, (x, y) in enumerate(chip_tiles)}
    chips = collect_chips([UPath(chips_dir)])
    tiles = grid_tiles(chip_bounds(chips))
    assert tiles is not None
    target = tmp_path / "imagery.pmtiles"
    write_imagery_pmtiles({tile: chips[chip_id] for tile, chip_id in tiles.items()}, target, "lossless", min_zoom)
    data = target.read_bytes()
    return Reader(lambda offset, length: data[offset : offset + length]), pixels


def _decoded(reader: Reader, z: int, x: int, y: int) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(reader.get(z, x, y))).convert("RGBA")).astype(int)


def test_imagery_overviews_average_each_block_of_four_children_down_to_the_min_zoom(tmp_path: Path) -> None:
    x, y = X - X % 4, Y - Y % 4
    block = [(x + dx, y + dy) for dy in (0, 1) for dx in (0, 1)]
    reader, pixels = _imagery(tmp_path, block, Z - 2)

    rows = [np.hstack([pixels[(x, y)], pixels[(x + 1, y)]]), np.hstack([pixels[(x, y + 1)], pixels[(x + 1, y + 1)]])]
    mosaic = np.vstack(rows).astype(int)
    average = (mosaic[0::2, 0::2] + mosaic[1::2, 0::2] + mosaic[0::2, 1::2] + mosaic[1::2, 1::2] + 2) // 4
    parent = _decoded(reader, Z - 1, x // 2, y // 2)
    assert np.array_equal(parent[..., :3], average)
    assert (parent[..., 3] == 255).all()
    assert not np.array_equal(pixels[(x, y)], pixels[(x + 1, y)])
    assert reader.get(Z - 2, x // 4, y // 4) is not None
    assert (reader.header()["min_zoom"], reader.header()["max_zoom"]) == (Z - 2, Z)


def test_an_imagery_overview_is_transparent_where_a_child_is_missing(tmp_path: Path) -> None:
    x, y = X - X % 2, Y - Y % 2
    reader, _ = _imagery(tmp_path, [(x, y), (x + 1, y), (x, y + 1)], Z - 1)

    alpha = _decoded(reader, Z - 1, x // 2, y // 2)[..., 3]
    half = alpha.shape[0] // 2
    assert (alpha[half:, half:] == 0).all()
    assert (alpha[:half, :half] == 255).all()


def test_overviews_refuse_chips_of_different_sizes(tmp_path: Path) -> None:
    chips_dir = tmp_path / "chips"
    chips_dir.mkdir()
    x, y = X - X % 2, Y - Y % 2
    _chip(chips_dir, x, y)
    _geotiff(chips_dir / "big.tif", "EPSG:3857", _transform(mercantile.xy_bounds(x + 1, y, Z), 128), size=128)
    chips = collect_chips([UPath(chips_dir)])
    tiles = grid_tiles(chip_bounds(chips))
    assert tiles is not None

    with pytest.raises(ValueError, match="differ in size"):
        write_imagery_pmtiles({tile: chips[c] for tile, c in tiles.items()}, tmp_path / "i.pmtiles", "high", Z - 1)


def test_imagery_without_a_min_zoom_has_only_the_chips_zoom(tmp_path: Path) -> None:
    reader, _ = _imagery(tmp_path, [(X, Y)], None)

    assert (reader.header()["min_zoom"], reader.header()["max_zoom"]) == (Z, Z)


def test_chips_from_several_folders_keep_the_first_file_of_each_name(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _chip(first, X, Y)
    _chip(second, X, Y)
    _chip(second, X + 1, Y)

    chips = collect_chips([UPath(first), UPath(second)])

    assert sorted(chips) == [f"OAM-{x}-{Y}-{Z}" for x in (X, X + 1)]
    assert chips[f"OAM-{X}-{Y}-{Z}"].parent == UPath(first)


def test_chips_are_tiles_by_their_georeferencing_whatever_their_name(tmp_path: Path) -> None:
    _chip(tmp_path, X, Y, name="esri_scene_a.tif")
    _chip(tmp_path, X + 1, Y, name="OAM-1-1-1.tif")
    chips = index_chips(UPath(tmp_path).iterdir())

    tiles = grid_tiles(chip_bounds(chips))

    assert tiles == {
        mercantile.Tile(X, Y, Z): "esri_scene_a",
        mercantile.Tile(X + 1, Y, Z): "OAM-1-1-1",
    }


def test_a_chip_georeferenced_in_epsg_4326_is_a_tile_too(tmp_path: Path) -> None:
    _geotiff(tmp_path / "chip.tif", "EPSG:4326", _transform(mercantile.bounds(X, Y, Z), 64))
    chips = index_chips(UPath(tmp_path).iterdir())

    assert grid_tile(chip_bounds(chips)["chip"]) == mercantile.Tile(X, Y, Z)


@pytest.mark.parametrize("other", ["scene", "zoom", "same-tile"])
def test_chips_that_are_not_tiles_at_one_zoom_are_no_grid(tmp_path: Path, other: str) -> None:
    _chip(tmp_path, X, Y)
    if other == "scene":
        _scene(tmp_path)
    elif other == "same-tile":
        _chip(tmp_path, X, Y, name="copy.tif")
    else:
        _chip(tmp_path, X // 2, Y // 2, Z - 1)
    chips = index_chips(UPath(tmp_path).iterdir())

    assert grid_tiles(chip_bounds(chips)) is None


def test_an_ungeoreferenced_chip_is_refused(tmp_path: Path) -> None:
    with rasterio.open(tmp_path / "plain.tif", "w", driver="GTiff", width=4, height=4, count=1, dtype="uint8") as tif:
        tif.write(np.zeros((1, 4, 4), dtype=np.uint8))

    with pytest.raises(ValueError, match="not georeferenced"):
        chip_bounds(index_chips(UPath(tmp_path).iterdir()))


@pytest.mark.skipif(shutil.which("tippecanoe") is None and "CI" not in os.environ, reason="tippecanoe is not installed")
def test_labels_pmtiles_merges_parquet_and_geojson_into_one_layer(tmp_path: Path) -> None:
    points, groups = tmp_path / "points.parquet", tmp_path / "groups.geojson"
    write_labels_parquet([_inside(X, Y, "tree")], ["class"], points)
    groups.write_text(json.dumps({"type": "FeatureCollection", "features": [_inside(X, Y, "tree_group")]}))
    target = tmp_path / "labels.pmtiles"

    write_labels_pmtiles([points, groups], Z, target)

    data = target.read_bytes()
    stats = Reader(lambda offset, length: data[offset : offset + length]).metadata()["tilestats"]
    assert [layer["layer"] for layer in stats["layers"]] == ["labels"]
    assert sorted(stats["layers"][0]["attributes"][0]["values"]) == ["tree", "tree_group"]


@pytest.mark.skipif(shutil.which("tippecanoe") is None and "CI" not in os.environ, reason="tippecanoe is not installed")
def test_labels_pmtiles_spans_the_min_zoom_to_the_chips_zoom(tmp_path: Path) -> None:
    points = tmp_path / "points.parquet"
    write_labels_parquet([_inside(X, Y, "tree")], ["class"], points)
    target = tmp_path / "labels.pmtiles"

    write_labels_pmtiles([points], Z, target, min_zoom=Z - 5)

    data = target.read_bytes()
    header = Reader(lambda offset, length: data[offset : offset + length]).header()
    assert (header["min_zoom"], header["max_zoom"]) == (Z - 5, Z)


@pytest.mark.skipif(shutil.which("tippecanoe") is None and "CI" not in os.environ, reason="tippecanoe is not installed")
def test_write_bundle_writes_one_imagery_file_per_input(tmp_path: Path) -> None:
    chips_dir = tmp_path / "chips"
    chips_dir.mkdir()
    _chip(chips_dir, X, Y)
    out = tmp_path / "bundle"
    out.mkdir()

    chips = collect_chips([UPath(chips_dir)])

    single = write_bundle({"image": chips}, [_inside(X, Y, "building")], ["class"], out)
    double = write_bundle({"pre": chips, "post": chips}, [_inside(X, Y, "building")], ["class"], out)

    assert sorted(single) == ["imagery_pmtiles", "labels_parquet", "labels_pmtiles", "thumbnail", "tiles_parquet"]
    assert all(path.stat().st_size > 0 for path in single.values())
    assert double["imagery_pmtiles_pre"].name == "imagery-pre.pmtiles"
    assert "imagery_pmtiles" not in double


@pytest.mark.skipif(shutil.which("tippecanoe") is None and "CI" not in os.environ, reason="tippecanoe is not installed")
def test_write_bundle_gives_both_pmtiles_the_min_zoom(tmp_path: Path) -> None:
    chips_dir = tmp_path / "chips"
    chips_dir.mkdir()
    _chip(chips_dir, X, Y)
    out = tmp_path / "bundle"
    out.mkdir()

    paths = write_bundle(
        {"image": collect_chips([UPath(chips_dir)])}, [_inside(X, Y, "building")], ["class"], out, min_zoom=Z - 1
    )

    for key in ("imagery_pmtiles", "labels_pmtiles"):
        data = paths[key].read_bytes()
        assert Reader(lambda offset, length, data=data: data[offset : offset + length]).header()["min_zoom"] == Z - 1


@pytest.mark.skipif(shutil.which("tippecanoe") is None and "CI" not in os.environ, reason="tippecanoe is not installed")
def test_a_bundle_of_images_that_are_not_tiles_has_no_imagery_pmtiles(tmp_path: Path) -> None:
    chips_dir = tmp_path / "chips"
    chips_dir.mkdir()
    _scene(chips_dir, "drone_a.tif")
    out = tmp_path / "bundle"
    out.mkdir()

    paths = write_bundle({"image": collect_chips([UPath(chips_dir)])}, [_inside(X, Y, "building")], ["class"], out)

    assert sorted(paths) == ["labels_parquet", "labels_pmtiles", "tiles_parquet"]
    row = pq.read_table(paths["tiles_parquet"]).to_pylist()[0]
    assert (row["chip_id"], row["num_features"]) == ("drone_a", 1)
    with pytest.raises(ValueError, match="not distinct web-mercator tiles"):
        read_tile_ids(UPath(paths["tiles_parquet"]))


def _cog_tiles(folder: Path, *positions: tuple[int, int]) -> tuple[dict, list[np.ndarray]]:
    folder.mkdir()
    pixels = [_chip(folder, x, y) for x, y in positions]
    tiles = grid_tiles(chip_bounds(collect_chips([UPath(folder)])))
    assert tiles is not None
    return tiles, pixels


def _write_cog(folder: Path, target: Path, quality: str = "lossless") -> None:
    chips = collect_chips([UPath(folder)])
    tiles = grid_tiles(chip_bounds(chips))
    assert tiles is not None
    write_imagery_cog({tile: chips[chip_id] for tile, chip_id in tiles.items()}, target, quality)


def _cog_window(cog: rasterio.DatasetReader, x: int, y: int) -> np.ndarray:
    window = cog.window(*mercantile.xy_bounds(x, y, Z)).round_offsets().round_lengths()
    assert (window.width, window.height) == (64, 64)
    return np.moveaxis(cog.read(window=window), 0, -1)


def test_imagery_cog_places_each_chip_and_leaves_the_gaps_transparent(tmp_path: Path) -> None:
    _, (first, last) = _cog_tiles(tmp_path / "chips", (X, Y), (X + 1, Y + 1))
    target = tmp_path / "imagery.tif"

    _write_cog(tmp_path / "chips", target)

    assert cog_validate(target, strict=True) == (True, [], [])
    with rasterio.open(target) as cog:
        assert (cog.crs.to_epsg(), cog.count, cog.compression) == (3857, 4, Compression.webp)
        assert np.array_equal(_cog_window(cog, X, Y)[..., :3], first)
        assert np.array_equal(_cog_window(cog, X + 1, Y + 1)[..., :3], last)
        assert cog.dataset_mask().sum() == 255 * 2 * 64 * 64


def test_far_apart_chips_give_a_small_valid_cog_with_overviews(tmp_path: Path) -> None:
    _, (first, last) = _cog_tiles(tmp_path / "chips", (X, Y), (X + 300, Y + 200))
    target = tmp_path / "imagery.tif"

    _write_cog(tmp_path / "chips", target)

    assert cog_validate(target, strict=True) == (True, [], [])
    assert target.stat().st_size < 5_000_000
    with rasterio.open(target) as cog:
        assert np.array_equal(_cog_window(cog, X + 300, Y + 200)[..., :3], last)
        assert cog.overviews(1) == [2, 4, 8, 16, 32, 64]
    with rasterio.open(target, overview_level=0) as half:
        window = half.window(*mercantile.xy_bounds(X, Y, Z)).round_offsets().round_lengths()
        shrunk = np.asarray(Image.fromarray(first).reduce(2)).astype(int)
        assert np.abs(np.moveaxis(half.read([1, 2, 3], window=window), 0, -1) - shrunk).max() <= 1


@pytest.mark.parametrize("quality", ["lossless", "high"])
def test_transparent_chip_edges_stay_transparent_in_cog_and_pmtiles(tmp_path: Path, quality: str) -> None:
    folder = tmp_path / "chips"
    _cog_tiles(folder, (X, Y), (X + 1, Y))
    edge = folder / f"OAM-{X}-{Y}-{Z}.tif"
    with rasterio.open(edge) as src:
        rgb, profile = src.read(), src.profile
    alpha = np.zeros((1, 64, 64), dtype="uint8")
    alpha[:, :, :32] = 255
    with rasterio.open(edge, "w", **(profile | {"count": 4, "photometric": "RGB", "alpha": "YES"})) as dst:
        dst.write(np.concatenate([rgb, alpha]))

    _write_cog(folder, tmp_path / "imagery.tif", quality)
    write_imagery_pmtiles({mercantile.Tile(X, Y, Z): edge}, tmp_path / "imagery.pmtiles", quality)

    with rasterio.open(tmp_path / "imagery.tif") as cog:
        in_cog, neighbour = _cog_window(cog, X, Y), _cog_window(cog, X + 1, Y)
    data = (tmp_path / "imagery.pmtiles").read_bytes()
    tile = Reader(lambda offset, length: data[offset : offset + length]).get(Z, X, Y)
    for image in (in_cog, np.asarray(Image.open(io.BytesIO(tile)))):
        assert (image[:, :32, 3] == 255).all() and (image[:, 32:, 3] == 0).all()
        if quality == "lossless":
            assert np.array_equal(image[:, :32, :3], np.moveaxis(rgb, 0, -1)[:, :32])
    assert (neighbour[..., 3] == 255).all()


@pytest.mark.parametrize(
    "change", [{"dtype": "uint16"}, {"count": 1}, {"count": 4, "photometric": "RGB", "alpha": "UNSPECIFIED"}]
)
def test_a_cog_of_chips_that_are_not_8_bit_rgb_is_refused(tmp_path: Path, change: dict) -> None:
    _retype(tmp_path / "chips", **change)
    chips = {"image": collect_chips([UPath(tmp_path / "chips")])}

    with pytest.raises(ValueError, match="a COG needs 8-bit RGB chips"):
        write_bundle(chips, [_inside(X, Y, "building")], ["class"], tmp_path, imagery_format="cog")


def test_a_cog_of_chips_of_two_sizes_is_refused(tmp_path: Path) -> None:
    _retype(tmp_path / "chips", width=32, height=32)

    with pytest.raises(ValueError, match="differ"):
        _write_cog(tmp_path / "chips", tmp_path / "imagery.tif")


def _retype(folder: Path, **change) -> None:
    _cog_tiles(folder, (X, Y), (X + 1, Y))
    path = folder / f"OAM-{X + 1}-{Y}-{Z}.tif"
    with rasterio.open(path) as src:
        profile = src.profile | change | {"transform": _transform(src.bounds, change.get("width", src.width))}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.ones((profile["count"], profile["height"], profile["width"]), dtype=profile["dtype"]))


def test_the_chip_width_is_read_from_the_first_chip(tmp_path: Path) -> None:
    _cog_tiles(tmp_path / "chips", (X, Y), (X + 1, Y))

    assert first_chip_width(str(tmp_path / "chips")) == 64


@pytest.mark.parametrize("last", [(X + 2000, Y + 2000), (X + 5000, Y)], ids=["square", "strip"])
def test_a_cog_of_chips_too_far_apart_is_refused(tmp_path: Path, last: tuple[int, int]) -> None:
    _cog_tiles(tmp_path / "chips", (X, Y), last)

    with pytest.raises(ValueError, match="too sparse for one file"):
        _write_cog(tmp_path / "chips", tmp_path / "imagery.tif")


@pytest.mark.parametrize("last", [(X, Y), (X, Y + 2)], ids=["one chip", "one column"])
def test_a_small_cog_is_valid(tmp_path: Path, last: tuple[int, int]) -> None:
    pixels = _cog_tiles(tmp_path / "chips", *dict.fromkeys([(X, Y), last]))[1]
    target = tmp_path / "imagery.tif"

    _write_cog(tmp_path / "chips", target)

    assert cog_validate(target, strict=True) == (True, [], [])
    with rasterio.open(target) as cog:
        assert np.array_equal(_cog_window(cog, X, Y)[..., :3], pixels[0])


def test_a_cog_of_chips_with_a_width_not_divisible_by_16_is_refused(tmp_path: Path) -> None:
    path = tmp_path / f"OAM-{X}-{Y}-{Z}.tif"
    _geotiff(path, "EPSG:3857", _transform(mercantile.xy_bounds(X, Y, Z), 50), size=50)

    with pytest.raises(ValueError, match="divisible by 16, got 50"):
        write_imagery_cog({mercantile.Tile(X, Y, Z): path}, tmp_path / "imagery.tif")


@pytest.mark.skipif(shutil.which("tippecanoe") is None and "CI" not in os.environ, reason="tippecanoe is not installed")
def test_write_bundle_adds_a_cog_per_input_when_asked(tmp_path: Path) -> None:
    chips_dir = tmp_path / "chips"
    chips_dir.mkdir()
    _chip(chips_dir, X, Y)
    out = tmp_path / "bundle"
    out.mkdir()
    chips = collect_chips([UPath(chips_dir)])
    features = [_inside(X, Y, "building")]

    single = write_bundle({"image": chips}, features, ["class"], out, "lossless", imagery_format="cog")
    lossless = single["imagery"].rename(tmp_path / "lossless.tif")
    double = write_bundle({"pre": chips, "post": chips}, features, ["class"], out, imagery_format="cog")

    assert {"imagery", "imagery_pmtiles"} <= set(single)
    assert single["imagery"].name == "imagery.tif"
    with rasterio.open(double["imagery_pre"]) as high:
        assert high.compression == Compression.webp
    assert lossless.stat().st_size > double["imagery_pre"].stat().st_size
    assert {double["imagery_pre"].name, double["imagery_post"].name} == {"imagery-pre.tif", "imagery-post.tif"}
    with pytest.raises(ValueError, match="imagery format must be one of"):
        write_bundle({"image": chips}, features, ["class"], out, imagery_format="jpeg")


def test_cogs_become_imagery_assets(tmp_path: Path) -> None:
    single = _dataset_item(tmp_path, {"imagery": "https://data.example/imagery.tif"})
    double = _dataset_item(tmp_path, {"imagery_pre": "https://data.example/imagery-pre.tif"})

    assert single.assets["imagery"].media_type == "image/tiff; application=geotiff; profile=cloud-optimized"
    assert double.assets["imagery_pre"].title == "Imagery (GeoTIFF), input pre"
    assert validate_item(single) == []


def _grey_chips(folder: Path, places: list[tuple[int, int]]) -> dict[Any, Path | UPath]:
    chips: dict[Any, Path | UPath] = {}
    for x, y in places:
        path = folder / f"OAM-{x}-{y}-{Z}.tif"
        profile = {"driver": "GTiff", "width": 256, "height": 256, "count": 3, "dtype": "uint8", "crs": "EPSG:3857"}
        with rasterio.open(path, "w", transform=_transform(mercantile.xy_bounds(x, y, Z), 256), **profile) as chip:
            chip.write(np.full((3, 256, 256), 128, dtype=np.uint8))
        chips[mercantile.Tile(x, y, Z)] = path
    return chips


@pytest.mark.parametrize("shape", ["polygon", "polygon with height", "line", "point"])
def test_thumbnail_draws_the_labels_where_they_are(tmp_path: Path, shape: str) -> None:
    chips = _grey_chips(tmp_path, [(X + i, Y + j) for i in range(5) for j in range(3)])
    west, south, east, north = box(*mercantile.bounds(X + 3, Y + 1, Z)).buffer(-1e-5).bounds
    middle = (south + north) / 2
    drawn = {
        "polygon": box(west, south, east, north),
        "polygon with height": force_3d(box(west, south, east, north), 12.0),
        "line": LineString([(west, middle), (east, middle)]),
        "point": Point((west + east) / 2, middle),
    }[shape]
    labels = tmp_path / "labels.parquet"
    write_labels_parquet([{"type": "Feature", "properties": {}, "geometry": mapping(drawn)}], [], labels)
    target = tmp_path / "thumbnail.webp"

    write_thumbnail(chips, labels, target)

    picture = np.asarray(Image.open(target).convert("RGB")).astype(int)
    height, width, _ = picture.shape
    row = picture[height * 3 // 4]
    redness = row[:, 0] - row[:, 1]
    assert redness[width * 5 // 6] > 20
    assert abs(redness[width // 6]) < 5


def test_thumbnail_shows_a_full_block_over_a_lone_chip_with_more_labels(tmp_path: Path) -> None:
    block = [(X + i, Y + j) for i in range(5) for j in range(3)]
    chips = _grey_chips(tmp_path, [*block, (X + 100, Y)])
    lone = [_inside(X + 100, Y, "a")] * 20
    labels = tmp_path / "labels.parquet"
    write_labels_parquet([*(_inside(x, y, "a") for x, y in block), *lone], ["class"], labels)
    target = tmp_path / "thumbnail.webp"

    write_thumbnail(chips, labels, target)

    left, top, right, bottom = np.asarray(Image.open(target).convert("L"))[[0, 0, -1, -1], [0, -1, 0, -1]]
    assert max(left, top, right, bottom) < 160


def _dataset_item(
    tmp_path: Path, bundle_hrefs: dict[str, str] | None, label_count: int | None = None, labels: dict | None = None
):
    labels_file = tmp_path / "labels.geojson"
    labels_file.write_text(json.dumps({"type": "FeatureCollection", "features": [labels or _inside(X, Y, "building")]}))
    return build_dataset_item(
        label_type="vector",
        label_tasks=["segmentation"],
        label_classes=[{"name": "class", "classes": ["building"]}],
        keywords=["building"],
        chips_hrefs={"image": "chips/"},
        labels_href=str(labels_file),
        title="Bundle Dataset",
        description="Chips and labels.",
        user_id="osm-user-42",
        providers=[{"name": "HOT", "roles": ["producer"]}],
        bundle_hrefs=bundle_hrefs,
        label_count=label_count,
    )


def test_bundle_files_become_assets_and_pmtiles_become_web_map_links(tmp_path: Path) -> None:
    hrefs = {
        "labels_parquet": "https://data.example/labels.parquet",
        "tiles_parquet": "https://data.example/tiles.parquet",
        "imagery_pmtiles": "https://data.example/imagery.pmtiles",
        "labels_pmtiles": "https://data.example/labels.pmtiles",
        "thumbnail": "https://data.example/thumbnail.webp",
    }
    item = _dataset_item(tmp_path, hrefs)

    add_bundle_links(item)

    assert item.assets["labels_parquet"].media_type == "application/vnd.apache.parquet"
    assert item.assets["imagery_pmtiles"].media_type == "application/vnd.pmtiles"
    assert item.assets["thumbnail"].roles == ["thumbnail"]
    links = {link.target: link for link in item.links if link.rel == "pmtiles"}
    assert set(links) == {hrefs["imagery_pmtiles"], hrefs["labels_pmtiles"]}
    assert links[hrefs["labels_pmtiles"]].extra_fields["pmtiles:layers"] == ["labels"]
    assert all(link.media_type is None for link in links.values())
    assert WEB_MAP_LINKS_SCHEMA in item.stac_extensions
    assert validate_item(item) == []


def test_the_label_count_is_the_row_count_of_labels_parquet(tmp_path: Path) -> None:
    item = _dataset_item(tmp_path, {"labels_parquet": "https://data.example/labels.parquet"}, label_count=0)

    assert item.assets["labels_parquet"].extra_fields["table:row_count"] == 0
    assert TABLE_SCHEMA in item.stac_extensions
    assert validate_item(item) == []


def test_an_item_without_a_bundle_gets_no_map_links(tmp_path: Path) -> None:
    item = _dataset_item(tmp_path, None)

    add_bundle_links(item)

    assert not [link for link in item.links if link.rel == "pmtiles"]
    assert WEB_MAP_LINKS_SCHEMA not in item.stac_extensions


def test_tiles_parquet_counts_every_class_property(tmp_path: Path) -> None:
    chips_dir = tmp_path / "chips"
    chips_dir.mkdir()
    _chip(chips_dir, X, Y)
    labels = tmp_path / "labels.parquet"
    standing, destroyed = _inside(X, Y, "x"), _inside(X, Y, "x")
    standing["properties"] = {"building": "yes"}
    destroyed["properties"] = {"destroyed:building": "yes"}
    write_labels_parquet([standing, destroyed], ["building", "destroyed:building"], labels)
    chips = collect_chips([UPath(chips_dir)])

    write_tiles_parquet(
        chips, chip_bounds(chips), labels, ["building", "destroyed:building"], tmp_path / "tiles.parquet"
    )

    row = pq.read_table(tmp_path / "tiles.parquet").to_pylist()[0]
    assert json.loads(row["class_counts"]) == {"building=yes": 1, "destroyed:building=yes": 1}


def test_tiles_parquet_leaves_missing_classes_out_of_the_counts(tmp_path: Path) -> None:
    chips_dir = tmp_path / "chips"
    chips_dir.mkdir()
    _chip(chips_dir, X, Y)
    labels = tmp_path / "labels.parquet"
    untagged = _inside(X, Y, "x")
    untagged["properties"]["class"] = None
    write_labels_parquet([untagged, _inside(X, Y, "yes")], ["class"], labels)
    chips = collect_chips([UPath(chips_dir)])

    write_tiles_parquet(chips, chip_bounds(chips), labels, ["class"], tmp_path / "tiles.parquet")

    row = pq.read_table(tmp_path / "tiles.parquet").to_pylist()[0]
    assert (row["num_features"], json.loads(row["class_counts"])) == (2, {"class=yes": 1})


def test_numeric_classes_are_written_as_their_str(tmp_path: Path) -> None:
    target = tmp_path / "labels.parquet"
    features = [_inside(X, Y, "x") for _ in range(4)]
    for feature, value in zip(features, [1, 2.5, None, "x"], strict=True):
        feature["properties"]["class"] = value

    write_labels_parquet(features, ["class"], target)

    assert pq.read_table(target).column("class").to_pylist() == ["1", "2.5", None, "x"]


def test_only_geotiffs_are_indexed_as_chips(tmp_path: Path) -> None:
    _chip(tmp_path, X, Y)
    (tmp_path / "notes.txt").write_text("not a chip")
    (tmp_path / "OAM-1-2-19.tif.aux.xml").write_text("sidecar")
    (tmp_path / "OAM-1-2-19").mkdir()

    chips = index_chips(UPath(tmp_path).iterdir())

    assert chips == {f"OAM-{X}-{Y}-{Z}": UPath(tmp_path) / f"OAM-{X}-{Y}-{Z}.tif"}


def test_tile_ids_come_from_tiles_parquet(tmp_path: Path) -> None:
    chips_dir = tmp_path / "chips"
    chips_dir.mkdir()
    _chip(chips_dir, X + 1, Y)
    _chip(chips_dir, X, Y)
    labels = tmp_path / "labels.parquet"
    write_labels_parquet([_inside(X, Y, "a")], ["class"], labels)
    chips = collect_chips([UPath(chips_dir)])
    write_tiles_parquet(chips, chip_bounds(chips), labels, ["class"], tmp_path / "tiles.parquet")

    assert read_tile_ids(UPath(tmp_path / "tiles.parquet")) == sorted(zxy_to_tileid(Z, x, Y) for x in (X, X + 1))


@pytest.mark.parametrize("quality", ["low", "90", ""])
def test_unknown_imagery_quality_is_refused(tmp_path: Path, quality: str) -> None:
    with pytest.raises(ValueError, match="must be one of"):
        write_imagery_pmtiles({}, tmp_path / "imagery.pmtiles", quality)


def test_a_gdal_vrt_is_not_opened_as_labels(tmp_path: Path) -> None:
    secret = tmp_path / "secret.csv"
    secret.write_text("class,WKT\nsecret,POINT (0 0)\n")
    vrt = tmp_path / "labels.vrt"
    vrt.write_text(
        f'<OGRVRTDataSource><OGRVRTLayer name="secret"><SrcDataSource>{secret}</SrcDataSource>'
        '<GeometryField encoding="WKT" field="WKT"/></OGRVRTLayer></OGRVRTDataSource>'
    )

    with pytest.raises(ValueError, match="neither GeoParquet nor GeoJSON"):
        read_labels(vrt.read_bytes(), AREA, ["class"])


def test_geojson_that_is_not_a_feature_collection_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "labels.geojson"
    target.write_text(json.dumps(_inside(X, Y, "a")))

    with pytest.raises(ValueError, match="FeatureCollection"):
        read_labels(target.read_bytes(), AREA, ["class"])


def test_geoparquet_with_a_null_crs_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "labels.parquet"
    gpd.GeoDataFrame.from_features([_inside(X, Y, "a")]).to_parquet(target)

    with pytest.raises(ValueError, match="naive geometries"):
        read_labels(target.read_bytes(), AREA, ["class"])


@pytest.mark.parametrize("body", [b"[" * 50000, b"\x89PNG\r\n"], ids=["nested-too-deep", "not-utf-8"])
def test_labels_that_are_not_json_are_refused_clearly(tmp_path: Path, body: bytes) -> None:
    target = tmp_path / "labels"
    target.write_bytes(body)

    with pytest.raises(ValueError, match="neither GeoParquet nor GeoJSON"):
        read_labels(target.read_bytes(), AREA, ["class"])


@pytest.mark.parametrize("class_property", ["tile_id", "chip_id", "index_right", "num_features"])
def test_tiles_parquet_takes_any_class_property_name(tmp_path: Path, class_property: str) -> None:
    _chip(tmp_path, X, Y)
    labels = tmp_path / "labels.parquet"
    feature = _inside(X, Y, "x")
    feature["properties"] = {class_property: "a"}
    write_labels_parquet([feature], [class_property], labels)
    chips = index_chips(UPath(tmp_path).iterdir())

    write_tiles_parquet(chips, chip_bounds(chips), labels, [class_property], tmp_path / "tiles.parquet")

    row = pq.read_table(tmp_path / "tiles.parquet").to_pylist()[0]
    assert (row["chip_id"], row["num_features"], row["class_counts"]) == (
        f"OAM-{X}-{Y}-{Z}",
        1,
        f'{{"{class_property}=a": 1}}',
    )


@pytest.mark.skipif(shutil.which("tippecanoe") is None and "CI" not in os.environ, reason="tippecanoe is not installed")
def test_labels_pmtiles_skips_null_geometries(tmp_path: Path) -> None:
    with_null = tmp_path / "with_null.geojson"
    null = {"type": "Feature", "properties": {"class": "none"}, "geometry": None}
    with_null.write_text(json.dumps({"type": "FeatureCollection", "features": [null, _inside(X, Y, "tree")]}))
    target = tmp_path / "labels.pmtiles"

    write_labels_pmtiles([with_null], Z, target)

    data = target.read_bytes()
    stats = Reader(lambda offset, length: data[offset : offset + length]).metadata()["tilestats"]
    assert stats["layers"][0]["attributes"][0]["values"] == ["tree"]


def _jpeg_chip_with_sidecar(folder: Path) -> None:
    path = folder / f"OAM-{X}-{Y}-{Z}.tif"
    with rasterio.open(path, "w", driver="JPEG", width=64, height=64, count=3, dtype="uint8") as chip:
        chip.write(np.zeros((3, 64, 64), dtype=np.uint8))
    with rasterio.open(path, "r+") as chip:
        chip.crs = rasterio.crs.CRS.from_epsg(4326)
        chip.transform = _transform(mercantile.bounds(X, Y, Z), 64)


@pytest.mark.parametrize("storage", ["local", "memory"])
def test_a_jpeg_chip_is_georeferenced_by_its_aux_xml_sidecar(tmp_path: Path, storage: str) -> None:
    _jpeg_chip_with_sidecar(tmp_path)
    assert (tmp_path / f"OAM-{X}-{Y}-{Z}.tif.aux.xml").exists()
    folder = UPath(tmp_path)
    if storage == "memory":
        folder = UPath("memory:///chips")
        for path in tmp_path.iterdir():
            (folder / path.name).write_bytes(path.read_bytes())
    chips = collect_chips([folder])

    assert grid_tiles(chip_bounds(chips)) == {mercantile.Tile(X, Y, Z): f"OAM-{X}-{Y}-{Z}"}


@pytest.mark.skipif(shutil.which("tippecanoe") is None and "CI" not in os.environ, reason="tippecanoe is not installed")
@pytest.mark.parametrize(("count", "dtype"), [(1, "uint8"), (3, "uint16")])
def test_tile_chips_that_are_not_8_bit_rgb_get_no_imagery_pmtiles(tmp_path: Path, count: int, dtype: str) -> None:
    transform = _transform(mercantile.xy_bounds(X, Y, Z), 4)
    profile = {"driver": "GTiff", "width": 4, "height": 4, "count": count, "dtype": dtype, "crs": "EPSG:3857"}
    with rasterio.open(tmp_path / "chip.tif", "w", transform=transform, **profile) as chip:
        chip.write(np.zeros((count, 4, 4), dtype=dtype))
    out = tmp_path / "bundle"
    out.mkdir()

    paths = write_bundle({"image": index_chips(UPath(tmp_path).iterdir())}, [_inside(X, Y, "a")], ["class"], out)

    assert sorted(paths) == ["labels_parquet", "labels_pmtiles", "tiles_parquet"]


@pytest.mark.parametrize(
    ("width", "location"),
    [(0.02, {"country": "Kenya", "country_code": "KE", "name": "Kakuma"}), (0.5, None)],
)
def test_an_item_names_its_place_unless_it_holds_several(tmp_path: Path, width: float, location: dict | None) -> None:
    area = box(34.86 - width / 2, 3.71, 34.86 + width / 2, 3.73)
    labels = {"type": "Feature", "properties": {"class": "a"}, "geometry": mapping(area)}

    item = _dataset_item(tmp_path, None, labels=labels)

    assert item.properties.get("fair:location") == location
    assert validate_item(item) == []
