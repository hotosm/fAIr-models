import json
from collections import Counter
from pathlib import Path

import geopandas as gpd
import mercantile
import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from shapely.affinity import scale
from shapely.geometry import box

from fair.stac.splits import chip_tile
from models.aedetr_mosquito_breeding_sites.dataset import find_windows, limit_backgrounds, prepare_dataset
from models.aedetr_mosquito_breeding_sites.predict import CLASS_NAMES


def check_split(split_dir: Path) -> list[int]:
    """Check that each box encloses the white pixels of its image, and return the image widths."""
    coco = json.loads((split_dir / "_annotations.coco.json").read_text())
    assert [(c["id"], c["name"]) for c in coco["categories"]] == list(enumerate(CLASS_NAMES))
    for image in coco["images"]:
        rows, cols = np.nonzero(np.asarray(Image.open(split_dir / image["file_name"]))[..., 0])
        boxes = [a["bbox"] for a in coco["annotations"] if a["image_id"] == image["id"]]
        white = [[cols.min(), rows.min(), np.ptp(cols) + 1, np.ptp(rows) + 1]] if len(rows) else []
        assert boxes == [pytest.approx(bbox, abs=0.01) for bbox in white]
    return [image["width"] for image in coco["images"]]


def test_find_windows_only_uses_chips_of_the_split() -> None:
    # Two neighboring blocks of 4 x 4 chips. In each, only the shifted window in the middle is complete.
    blocks = {"train": mercantile.Tile(100, 200, 20), "valid": mercantile.Tile(101, 200, 20)}
    chips = {split: dict.fromkeys(mercantile.children(block, zoom=22), Path()) for split, block in blocks.items()}

    windows = {split: find_windows(chips[split], split) for split in blocks}

    assert Counter(len(window) for window in windows["train"]) == {2: 5}
    assert Counter(len(window) for window in windows["valid"]) == {2: 4}
    with_single_chips = {split: find_windows(chips[split], split, single_chips=True) for split in blocks}
    assert Counter(len(window) for window in with_single_chips["train"]) == {1: 16, 2: 5}
    assert with_single_chips["valid"] == windows["valid"]
    for split in blocks:
        assert {tile for window in windows[split] for row in window for tile in row} == set(chips[split])


def test_limit_backgrounds_keeps_all_labels_and_drops_black_images_first(tmp_path: Path) -> None:
    # Three images with labels, the first repeated, then two black and eight gray ones without labels.
    samples = [((mercantile.Tile(x, 0, 21),),) for x in (0, 0, 1, 2, *range(3, 13))]
    boxes = {window: [(0, [0, 0, 1, 1])] if window[0][0].x < 3 else [] for window in samples}
    image_paths = {window: tmp_path / f"{window[0][0].x}.png" for window in samples}
    for window, path in image_paths.items():
        Image.new("RGB", (8, 8), "black" if window[0][0].x in (3, 4) else "gray").save(path)

    def kept(max_share: float) -> list[int]:
        return [window[0][0].x for window in limit_backgrounds(samples, boxes, image_paths, max_share)]

    assert kept(1.0) == [0, 0, 1, 2, *range(3, 13)]
    assert kept(0.5) == [0, 0, 1, 2, 5, 7, 9, 11]
    assert kept(0.0) == [0, 0, 1, 2]


def test_prepare_dataset_uses_single_chips_below_zoom_22(toy_chips: Path, toy_labels: Path, tmp_path: Path) -> None:
    names = sorted(path.name for path in toy_chips.iterdir())
    split_info = {"train_chip_names": names[:4], "val_chip_names": names[4:6], "test_chip_names": names[6:]}
    prepare_dataset(toy_chips, toy_labels, split_info, tmp_path)

    assert check_split(tmp_path / "train") == [256] * 4
    assert check_split(tmp_path / "valid") == [256] * 2
    assert check_split(tmp_path / "test") == [256] * 2


def test_prepare_dataset_joins_chips_at_zoom_22(tmp_path: Path) -> None:
    # A white object covers the middle of 2 x 2 chips, so each chip holds a quarter. The extra train
    # chip is in no complete window, so the other three quarters of its image are black and have no label.
    train, valid, test = (mercantile.Tile(x, 880960, 21) for x in (1546744, 1546748, 1546752))
    extra = mercantile.Tile(train.x + 1, train.y, 21)
    objects = [scale(box(*mercantile.xy_bounds(parent)), 0.5, 0.5) for parent in (train, extra, valid, test)]
    gpd.GeoDataFrame({"label": [0, 1, 2, 1]}, geometry=objects, crs=3857).to_crs(4326).to_file(
        tmp_path / "labels.geojson"
    )

    def write_chips(tiles: list[mercantile.Tile]) -> list[str]:
        names = [f"OAM-{tile.x}-{tile.y}-{tile.z}.tif" for tile in tiles]
        for tile, name in zip(tiles, names, strict=True):
            pixels = np.zeros((3, 8, 8), dtype=np.uint8)
            row, col = 4 * (1 - tile.y % 2), 4 * (1 - tile.x % 2)
            pixels[:, row : row + 4, col : col + 4] = 255
            profile = {"driver": "GTiff", "width": 8, "height": 8, "count": 3, "dtype": "uint8"}
            with rasterio.open(
                tmp_path / name, "w", **profile, crs="EPSG:3857", transform=from_origin(0, 8, 1, 1)
            ) as dst:
                dst.write(pixels)
        return names

    split_info = {
        "train_chip_names": write_chips([*mercantile.children(train), mercantile.children(extra)[0]]),
        "val_chip_names": write_chips(mercantile.children(valid)),
        "test_chip_names": write_chips(mercantile.children(test)),
    }
    prepare_dataset(tmp_path, tmp_path, split_info, tmp_path / "out")

    assert check_split(tmp_path / "out" / "train") == [16, 16]
    assert check_split(tmp_path / "out" / "valid") == [16]
    assert check_split(tmp_path / "out" / "test") == [16]


def test_prepare_dataset_repeats_rare_classes_only_in_train(toy_chips: Path, tmp_path: Path) -> None:
    # Four chips with waste, one with a water tank and three without labels.
    names = sorted(path.name for path in toy_chips.iterdir())
    objects = [scale(box(*mercantile.xy_bounds(chip_tile(name))), 0.25, 0.25) for name in names[:5]]
    labels = gpd.GeoDataFrame({"label": [1, 1, 1, 1, 2]}, geometry=objects, crs=3857).to_crs(4326)
    labels.to_file(tmp_path / "labels.geojson")
    split_info = dict.fromkeys(["train_chip_names", "val_chip_names", "test_chip_names"], names)
    prepare_dataset(toy_chips, tmp_path, split_info, tmp_path / "out")

    def count_images(split: str) -> tuple[int, Counter[int]]:
        coco = json.loads((tmp_path / "out" / split / "_annotations.coco.json").read_text())
        assert len({image["id"] for image in coco["images"]}) == len(coco["images"])
        assert len({image["file_name"] for image in coco["images"]}) == len(names)
        return len(coco["images"]), Counter(a["category_id"] for a in coco["annotations"])

    assert count_images("train") == (9, {1: 4, 2: 2})
    assert count_images("valid") == (8, {1: 4, 2: 1})
