import json
from pathlib import Path

import mercantile
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from fair.sample import pack_sample, unpack_sample

ZOOM = 19
FIRST = mercantile.tile(85.3, 27.7, ZOOM)
SIZE = 128
TAGS = {"building": "yes", "diameter_crown": "5.1 m"}


def write_sample(
    root: Path, columns: int, rows: int, missing: int | None = None, count: int = 1, dtype: str = "uint16"
) -> dict[str, np.ndarray]:
    chips = root / "chips-image"
    chips.mkdir(parents=True)
    written = {}
    for index in range(columns * rows):
        if index == missing:
            continue
        tile = mercantile.Tile(x=FIRST.x + index % columns, y=FIRST.y + index // columns, z=ZOOM)
        gradient = np.add.outer(np.arange(SIZE), np.arange(SIZE)) % 200 + index
        pixels = np.stack([gradient + 10 * band for band in range(count)]).astype(dtype)
        name = f"OAM-{tile.x}-{tile.y}-{tile.z}.tif"
        profile = {"driver": "GTiff", "width": SIZE, "height": SIZE, "count": count, "dtype": dtype}
        bounds = mercantile.bounds(tile)
        transform = from_bounds(bounds.west, bounds.south, bounds.east, bounds.north, SIZE, SIZE)
        with rasterio.open(chips / name, "w", crs="EPSG:4326", transform=transform, **profile) as chip:
            chip.write(pixels)
        written[name] = pixels
    west, south, east, north = mercantile.bounds(FIRST)
    label = {"type": "Polygon", "coordinates": [[[west, south], [east, south], [east, north], [west, south]]]}
    (root / "labels").mkdir()
    feature = {"type": "Feature", "properties": {"building": "yes", "tags": TAGS}, "geometry": label}
    (root / "labels" / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))
    item = {
        "type": "Feature",
        "properties": {"label:properties": ["building"]},
        "assets": {
            "chips-image": {"href": "chips-image", "type": "image/tiff; application=geotiff", "roles": ["data"]},
            "labels": {"href": "labels/labels.geojson", "type": "application/geo+json", "roles": ["labels"]},
        },
    }
    (root / "stac-item.json").write_text(json.dumps(item))
    return written


@pytest.mark.parametrize(
    ("count", "dtype", "max_mean_error"),
    [(1, "uint16", 0), (4, "uint8", 0), (3, "uint8", 3)],
    ids=["one-band-uint16-lossless", "rgb-nir-lossless", "rgb-webp"],
)
def test_a_packed_sample_unpacks_to_the_same_chips_and_labels(
    tmp_path: Path, count: int, dtype: str, max_mean_error: float
) -> None:
    written = write_sample(tmp_path / "sample", columns=3, rows=2, count=count, dtype=dtype)

    pack_sample(tmp_path / "sample" / "stac-item.json")
    unpacked = unpack_sample(tmp_path / "sample" / "stac-item.json", tmp_path / "out")

    assert sorted(p.name for p in (tmp_path / "sample").iterdir()) == ["image.tif", "labels.parquet", "stac-item.json"]
    chips = {p.name: p for p in (tmp_path / "out" / "chips-image").iterdir()}
    assert sorted(chips) == sorted(written)
    for name, chip in chips.items():
        with rasterio.open(chip) as source:
            assert np.abs(source.read().astype(int) - written[name].astype(int)).mean() <= max_mean_error
            x, y, z = map(int, Path(name).stem.split("-")[1:])
            tile = mercantile.Tile(x=x, y=y, z=z)
            assert tuple(source.bounds) == pytest.approx(mercantile.bounds(tile))
            assert source.crs == "EPSG:4326"
    labels = json.loads((tmp_path / "out" / "labels" / "labels.geojson").read_text())["features"]
    assert [feature["properties"] for feature in labels] == [{"building": "yes", "tags": TAGS}]
    assets = json.loads(unpacked.read_text())["assets"]
    assert assets["chips-image"]["href"] == "chips-image"
    assert assets["labels"]["href"] == "labels/labels.geojson"


def test_packing_drops_an_opaque_alpha_band(tmp_path: Path) -> None:
    written = write_sample(tmp_path / "sample", columns=3, rows=2, count=4, dtype="uint8")
    for name in written:
        with rasterio.open(tmp_path / "sample" / "chips-image" / name, "r+") as source:
            source.write(np.full((SIZE, SIZE), 255, dtype="uint8"), 4)

    pack_sample(tmp_path / "sample" / "stac-item.json")
    unpack_sample(tmp_path / "sample" / "stac-item.json", tmp_path / "out")

    for chip in (tmp_path / "out" / "chips-image").iterdir():
        with rasterio.open(chip) as source:
            assert source.count == 3
            assert np.abs(source.read().astype(int) - written[chip.name][:3].astype(int)).mean() <= 3


def test_packing_rejects_chips_that_leave_a_hole_in_the_tile_rectangle(tmp_path: Path) -> None:
    write_sample(tmp_path / "sample", columns=3, rows=2, missing=4)

    with pytest.raises(ValueError, match="do not fill a 3 x 2 tile rectangle"):
        pack_sample(tmp_path / "sample" / "stac-item.json")
    assert len(list((tmp_path / "sample" / "chips-image").glob("*.tif"))) == 5
    assert (tmp_path / "sample" / "labels" / "labels.geojson").is_file()


def test_unpacking_rejects_imagery_outside_web_mercator(tmp_path: Path) -> None:
    write_sample(tmp_path / "sample", columns=3, rows=2)
    pack_sample(tmp_path / "sample" / "stac-item.json")
    imagery = tmp_path / "sample" / "image.tif"
    with rasterio.open(imagery) as source:
        profile, pixels = source.profile | {"driver": "GTiff", "crs": "EPSG:4326"}, source.read()
    with rasterio.open(imagery, "w", **profile) as reprojected:
        reprojected.write(pixels)

    with pytest.raises(ValueError, match="a packed sample is in EPSG:3857"):
        unpack_sample(tmp_path / "sample" / "stac-item.json", tmp_path / "out")
