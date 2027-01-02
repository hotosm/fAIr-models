import json
import random
from typing import Any

import mercantile
import pytest
from shapely.geometry import LineString, Polygon, box, mapping, shape
from shapely.ops import unary_union

from fair.stac.splits import block_intervals, chip_tile, spatial_split, split_areas


def tile_box(x: int, y: int) -> Polygon:
    return box(*mercantile.bounds(mercantile.Tile(x, y, 19)))


def test_chip_names_become_one_unioned_area_per_split():
    areas = split_areas(
        {
            "train_chip_names": ["OAM-386400-220000-19.tif", "OAM-386401-220000-19.tif"],
            "val_chip_names": ["386403-220000-19.tif"],
            "test_chip_names": ["custom-prefix-386405-220000-19.tif"],
        }
    )

    splits = {feature["properties"]["ml-aoi:split"]: shape(feature["geometry"]) for feature in areas["features"]}
    assert list(splits) == ["train", "validate", "test"]
    assert splits["train"].equals(tile_box(386400, 220000).union(tile_box(386401, 220000)))
    assert splits["validate"].equals(tile_box(386403, 220000))
    assert splits["test"].equals(tile_box(386405, 220000))


def test_split_areas_given_by_the_model_win_over_chip_names():
    train, val = box(85.30, 27.70, 85.31, 27.71), box(85.31, 27.70, 85.32, 27.71)
    areas = split_areas(
        {
            "train_chip_names": ["OAM-386400-220000-19.tif"],
            "split_areas": {"train": train.__geo_interface__, "val": val.__geo_interface__},
        }
    )

    assert [shape(feature["geometry"]) for feature in areas["features"]] == [train, val]


def test_a_split_info_without_a_validation_split_is_refused():
    with pytest.raises(ValueError, match="needs train and val"):
        split_areas({"train_chip_names": ["OAM-386400-220000-19.tif"], "test_chip_names": ["OAM-386401-220000-19.tif"]})


@pytest.mark.parametrize("name", ["esri_scene_a.tif", "OAM-1-2.tif", "OAM-99999999-1-3.tif"])
def test_a_chip_name_without_a_valid_tile_is_refused(name: str):
    with pytest.raises(ValueError, match=f"Chip {name} does not end in a valid x-y-z tile"):
        split_areas({"train_chip_names": [name], "val_chip_names": ["OAM-386403-220000-19.tif"]})


def test_split_areas_outside_lon_lat_are_refused():
    utm = box(500000, 3000000, 500005, 3000005).__geo_interface__
    with pytest.raises(ValueError, match="outside EPSG:4326"):
        split_areas({"split_areas": {"train": utm, "val": utm}})


def test_an_invalid_split_area_is_refused():
    bowtie = {"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]]}
    valid = box(2, 0, 3, 1).__geo_interface__
    with pytest.raises(ValueError, match="split_areas\\['train'\\] is not a valid geometry"):
        split_areas({"split_areas": {"train": bowtie, "val": valid}})


@pytest.mark.parametrize(
    ("shared_key", "pair"), [("val_chip_names", "train and validate"), ("test_chip_names", "train and test")]
)
def test_overlapping_splits_are_refused(shared_key: str, pair: str):
    split_info = {
        "train_chip_names": ["OAM-386400-220000-19.tif", "OAM-386401-220000-19.tif"],
        "val_chip_names": ["OAM-386402-220000-19.tif"],
    }
    split_info[shared_key] = ["OAM-386401-220000-19.tif"]
    with pytest.raises(ValueError, match=f"{pair} areas overlap"):
        split_areas(split_info)


def grid(size: int) -> list[str]:
    return [f"OAM-{386400 + x}-{220000 + y}-19.tif" for x in range(size) for y in range(size)]


def test_spatial_split_leaves_a_tile_between_test_and_the_other_splits():
    info = spatial_split(grid(16), val_ratio=0.2, test_ratio=0.1, seed=7)

    areas = {f["properties"]["ml-aoi:split"]: shape(f["geometry"]) for f in split_areas(info)["features"]}
    assert not areas["test"].intersects(areas["train"])
    assert not areas["test"].intersects(areas["validate"])
    assert info["test_count"] >= 0.1 * 256
    assert info["val_count"] >= 0.2 / 0.9 * (info["train_count"] + info["val_count"])
    assert info["train_count"] + info["val_count"] + info["test_count"] < 256


def test_spatial_split_puts_whole_four_by_four_blocks_in_test():
    info = spatial_split(grid(16), val_ratio=0.2, test_ratio=0.1, seed=7)

    blocks = {(chip_tile(name).x // 4, chip_tile(name).y // 4) for name in info["test_chip_names"]}
    assert info["test_count"] == 16 * len(blocks)


def test_spatial_split_shrinks_the_blocks_of_a_dataset_that_fits_in_one():
    info = spatial_split(grid(4), val_ratio=0.2, test_ratio=0.1, seed=7, min_piece=1)

    assert info["block_size"] < 4
    assert min(info["train_count"], info["val_count"], info["test_count"]) > 0


def test_spatial_split_refuses_chips_that_all_touch_each_other():
    with pytest.raises(ValueError, match="label a larger area"):
        spatial_split(grid(2), val_ratio=0.2, test_ratio=0.1, seed=7)


def write_labels(path, features: list[tuple[Any, str]]) -> str:
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {"type": "Feature", "properties": {"label": c}, "geometry": mapping(g)} for g, c in features
                ],
            }
        )
    )
    return str(path)


def test_spatial_split_drops_chips_a_test_label_reaches_beyond_the_gap(tmp_path):
    rows = [tile_box(386400, 220000 + row).union(tile_box(386415, 220000 + row)).envelope for row in range(16)]
    roads = [(LineString([(r.bounds[0], r.centroid.y), (r.bounds[2], r.centroid.y)]), "road") for r in rows]
    info = spatial_split(grid(16), 0.2, 0.1, seed=7, labels=write_labels(tmp_path / "labels.geojson", roads))

    test_area = unary_union([tile_box(chip_tile(n).x, chip_tile(n).y) for n in info["test_chip_names"]])
    crossing = [road for road, _ in roads if road.intersects(test_area)]
    others = info["train_chip_names"] + info["val_chip_names"]
    assert crossing and not any(
        road.intersects(tile_box(chip_tile(n).x, chip_tile(n).y)) for road in crossing for n in others
    )


def test_spatial_split_puts_a_rare_class_in_test(tmp_path):
    blocks = [(x, y) for x in range(4) for y in range(4)]
    rare = set(random.Random(1).sample(blocks, 4))
    labels = [
        (tile_box(386400 + 4 * x + 1, 220000 + 4 * y + 1).centroid.buffer(1e-6), "metal" if (x, y) in rare else "tile")
        for x, y in blocks
    ]
    info = spatial_split(grid(16), 0.2, 0.25, seed=7, labels=write_labels(tmp_path / "labels.geojson", labels))

    test_blocks = {
        (chip_tile(n).x // 4 - 386400 // 4, chip_tile(n).y // 4 - 220000 // 4) for n in info["test_chip_names"]
    }
    assert len(test_blocks & rare) == 1 and len(test_blocks - rare) == 3


@pytest.mark.parametrize("seed", range(5))
def test_spatial_split_balances_label_counts_not_only_which_classes_a_block_holds(tmp_path, seed: int):
    blocks = [(x, y) for x in range(4) for y in range(4)]
    crowded, *sparse = random.Random(seed).sample(blocks, 4)
    labels = []
    for x, y in blocks:
        centre = tile_box(386400 + 4 * x + 1, 220000 + 4 * y + 1).centroid
        labels.append((centre.buffer(1e-6), "metal"))
        tiles = 30 if (x, y) == crowded else 1 if (x, y) in sparse else 0
        labels += [(centre.buffer(1e-7 * (i + 1)), "tile") for i in range(tiles)]
    labels_path = write_labels(tmp_path / "labels.geojson", labels)
    info = spatial_split(grid(16), 0.2, 0.25, seed=seed, labels=labels_path, tries=1, min_train_share=0)

    test_blocks = {
        (chip_tile(n).x // 4 - 386400 // 4, chip_tile(n).y // 4 - 220000 // 4) for n in info["test_chip_names"]
    }
    assert crowded not in test_blocks and len(test_blocks & set(sparse)) >= 2


def test_spatial_split_widens_the_gap_on_request():
    info = spatial_split(grid(16), val_ratio=0.2, test_ratio=0.1, seed=7, gap_tiles=2)

    test = [chip_tile(name) for name in info["test_chip_names"]]
    others = [chip_tile(name) for name in info["train_chip_names"] + info["val_chip_names"]]
    assert min(max(abs(a.x - b.x), abs(a.y - b.y)) for a in test for b in others) == 3


def test_spatial_split_refuses_chips_of_several_zooms():
    with pytest.raises(ValueError, match="several zooms"):
        spatial_split([*grid(8), "OAM-0-0-17.tif"], 0.2, 0.1, seed=0)


def test_spatial_split_keeps_val_at_least_half_its_ratio_after_small_pieces_are_dropped():
    info = spatial_split(grid(6), 0.3, 0.1, seed=0)
    kept = info["train_count"] + info["val_count"] + info["test_count"]
    assert info["val_count"] >= 0.3 * kept / 2


def test_spatial_split_keeps_edge_blocks_smaller_than_min_piece_out_of_test_and_val(tmp_path):
    names = [f"OAM-{386403 + x}-220000-19.tif" for x in range(20)]
    labels = [(tile_box(386403 + x, 220000).buffer(-1e-5), "a" if x % 2 else "b") for x in range(20)]
    info = spatial_split(names, 0.2, 0.1, seed=42, labels=write_labels(tmp_path / "labels.geojson", labels))
    assert info["test_count"] >= 4 and info["val_count"] >= 4


def pieces(tiles: set[tuple[int, int, int]]) -> list[set[tuple[int, int, int]]]:
    left, found = set(tiles), []
    while left:
        piece, stack = set(), [left.pop()]
        while stack:
            x, y, z = stack.pop()
            piece.add((x, y, z))
            near = {(x + dx, y + dy, z) for dx in (-1, 0, 1) for dy in (-1, 0, 1)} & left
            left -= near
            stack += near
        found.append(piece)
    return found


def test_spatial_split_keeps_test_pieces_of_a_holey_block_at_least_min_piece():
    rng = random.Random(6)
    names = [f"OAM-{386400 + x}-{220000 + y}-19.tif" for x in range(12) for y in range(12) if rng.random() < 0.6]
    info = spatial_split(names, 0.2, 0.1, seed=0)
    test = {tuple(chip_tile(name)) for name in info["test_chip_names"]}
    assert min(map(len, pieces(test))) >= 4
    split = {name for key in ("train", "val", "test") for name in info[f"{key}_chip_names"]}
    gap = {(x + dx, y + dy, z) for x, y, z in test for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    assert all(tuple(chip_tile(name)) in gap for name in set(names) - split)


def test_spatial_split_refuses_a_test_split_that_returning_small_pieces_left_under_half_its_ratio():
    rng = random.Random(70)
    names = [f"OAM-{386400 + x}-{220000 + y}-19.tif" for x in range(14) for y in range(14) if rng.random() < 0.5]
    with pytest.raises(ValueError, match="test and val at least half their ratios"):
        spatial_split(names, 0.2, 0.1, seed=0, tries=1)


def test_spatial_split_refuses_a_val_left_only_with_pieces_under_min_piece():
    with pytest.raises(ValueError, match="label a larger area"):
        spatial_split(grid(5), 0.1, 0.1, seed=0)


def test_spatial_split_keeps_the_most_train_chips_only_among_tries_within_0_01_of_the_best_balance(tmp_path):
    rng = random.Random(5)
    labels = write_labels(
        tmp_path / "labels.geojson",
        [
            (tile_box(386400 + x, 220000 + y).buffer(-1e-5), "rare" if rng.random() < 0.08 else "common")
            for x in range(12)
            for y in range(12)
            if rng.random() < 0.7
        ],
    )

    def imbalance(info: dict[str, Any]) -> float:
        kept = info["train_count"] + info["val_count"] + info["test_count"]
        val, test = info["val_count"] / kept, info["test_count"] / kept
        return max(max(abs(v - val), abs(t - test)) for _, v, t in info["class_shares"].values())

    best = spatial_split(grid(12), 0.2, 0.1, seed=0, labels=labels)
    one = [spatial_split(grid(12), 0.2, 0.1, seed=s, tries=1, labels=labels) for s in range(10)]
    assert imbalance(best) <= min(map(imbalance, one)) + 0.01
    assert best["train_count"] < max(info["train_count"] for info in one)


def test_spatial_split_puts_at_least_half_its_ratio_of_the_labels_in_test(tmp_path):
    rng = random.Random(0)
    labelled = {(386400 + x, 220000 + y) for x in range(5) for y in range(12) if rng.random() < 0.8}
    labels = write_labels(
        tmp_path / "labels.geojson", [(tile_box(x, y).buffer(-1e-5), "building") for x, y in labelled]
    )

    for seed in range(20):
        try:
            info = spatial_split(grid(12), 0.2, 0.1, seed=seed, tries=1, labels=labels)
        except ValueError:
            continue
        in_test = [name for name in info["test_chip_names"] if (chip_tile(name).x, chip_tile(name).y) in labelled]
        assert len(in_test) >= 0.1 * len(labelled) / 2


def test_spatial_split_scales_its_default_block_and_gap_with_zoom():
    chips = [f"OAM-{1545600 + x}-{880000 + y}-21.tif" for x in range(64) for y in range(64)]

    info = spatial_split(chips, 0.2, 0.1, seed=0)

    assert (info["block_size"], info["gap_tiles"]) == (16, 4)
    assert spatial_split(chips, 0.2, 0.1, seed=0, block_size=4, gap_tiles=1)["block_size"] == 4


def test_spatial_split_takes_single_chips_below_zoom_19_where_one_chip_is_about_150_m():
    # A one-row strip at zoom 18: a 2 x 2 block holds at most 2 chips.
    strip = [f"OAM-{193344 + x}-110119-18.tif" for x in range(40)]

    info = spatial_split(strip, 0.2, 0.1, seed=0)

    assert (info["block_size"], info["min_piece"]) == (2, 1)
    assert info["test_count"] >= 2


def test_spatial_split_refuses_labels_that_touch_no_chip(tmp_path):
    far = box(0, 0, 0.001, 0.001)
    with pytest.raises(ValueError, match="touches a chip"):
        spatial_split(grid(10), 0.2, 0.1, seed=0, labels=write_labels(tmp_path / "labels.geojson", [(far, "building")]))


@pytest.mark.parametrize("ratios", [(0.2, 0), (0, 0.1), (0.6, 0.4)])
def test_spatial_split_refuses_ratios_that_leave_a_split_empty(ratios: tuple[float, float]):
    with pytest.raises(ValueError, match="must be above 0"):
        spatial_split(grid(10), *ratios, seed=0)


@pytest.mark.parametrize(
    ("block_size", "tries", "min_piece", "gap_tiles"), [(0, 10, 4, 1), (4, 0, 4, 1), (4, 10, 0, 1), (4, 10, 4, -1)]
)
def test_spatial_split_refuses_options_out_of_range(block_size: int, tries: int, min_piece: int, gap_tiles: int):
    with pytest.raises(ValueError, match="must be at least 1"):
        spatial_split(grid(10), 0.2, 0.1, 0, block_size, tries=tries, min_piece=min_piece, gap_tiles=gap_tiles)


def test_spatial_split_shrinks_blocks_that_overfill_test():
    names = [f"OAM-{386401 + x}-{220001 + y}-19.tif" for x in range(7) for y in range(6)]
    info = spatial_split(names, 0.2, 0.1, seed=0)
    assert info["block_size"] == 2 and info["test_count"] <= 2 * 0.1 * 42


def test_spatial_split_keeps_the_try_with_the_most_train_chips_and_records_its_seed():
    one = spatial_split(grid(12), 0.2, 0.1, seed=3, tries=1)
    best = spatial_split(grid(12), 0.2, 0.1, seed=3, tries=10)

    assert best["train_count"] > one["train_count"]
    assert spatial_split(grid(12), 0.2, 0.1, seed=best["seed"], tries=1)["test_chip_names"] == best["test_chip_names"]


@pytest.mark.parametrize("seed", range(5))
def test_spatial_split_leaves_no_test_or_val_piece_below_min_piece(seed: int):
    info = spatial_split(grid(10), 0.2, 0.1, seed=seed)

    for key in ("val", "test"):
        assert min(map(len, pieces({tuple(chip_tile(n)) for n in info[f"{key}_chip_names"]}))) >= 4


def test_spatial_split_refuses_an_area_whose_train_would_be_smaller_than_min_train_share():
    with pytest.raises(ValueError, match="train at least 90%"):
        spatial_split(grid(8), 0.3, 0.2, seed=1, min_train_share=0.9)


def recall(summed: dict[str, float]) -> dict[str, float]:
    return {"recall": summed.get("tp", 0) / summed["actual"]}


def block_of_chips(x0: int, found: int, y0: int = 0) -> dict[str, dict[str, int]]:
    tiles = [(386400 + x0 + x, 220000 + y0 + y) for x in range(4) for y in range(4)]
    return {f"OAM-{x}-{y}-19.tif": {"tp": found, "actual": 1} for x, y in tiles}


def test_block_intervals_leave_out_whole_blocks():
    counts = {**block_of_chips(0, 1), **block_of_chips(8, 0), **block_of_chips(16, 1)}

    result = block_intervals(counts, recall, block_size=4)

    # Without each block recall is 0.5, 1 and 0.5: standard error 1/3, t quantile 4.3027 on 2 degrees of freedom.
    assert result["blocks"] == 3
    assert result["metrics"]["recall"] == pytest.approx([2 / 3 - 4.3027 / 3, 2 / 3 + 4.3027 / 3], abs=1e-4)


def test_block_intervals_give_the_change_from_the_baseline_on_the_same_blocks():
    counts = {**block_of_chips(0, 1), **block_of_chips(8, 0), **block_of_chips(16, 0)}

    baseline = {name: {**found, "tp": 0} for name, found in counts.items()}

    result = block_intervals(counts, recall, block_size=4, baseline_counts=baseline)
    same = block_intervals(counts, recall, block_size=4, baseline_counts=counts)

    assert result["change"]["recall"] == result["metrics"]["recall"]
    assert same["change"]["recall"] == [0.0, 0.0]


@pytest.mark.parametrize("offsets", [(0, 8, 16), (0,), (0, 16), ()], ids=["extra", "missing", "different", "empty"])
def test_block_intervals_reject_a_baseline_on_different_chips(offsets: tuple[int, ...]):
    counts = {**block_of_chips(0, 1), **block_of_chips(8, 1)}
    baseline = {name: values for offset in offsets for name, values in block_of_chips(offset, 1).items()}

    with pytest.raises(ValueError, match="same test chips"):
        block_intervals(counts, recall, block_size=4, baseline_counts=baseline)


@pytest.mark.parametrize("y0", [0, 4], ids=["side", "corner"])
def test_block_intervals_leave_out_touching_blocks_together(y0: int):
    counts = {**block_of_chips(0, 1), **block_of_chips(4, 0, y0), **block_of_chips(12, 1)}

    baseline = {name: {**found, "tp": 0} for name, found in counts.items()}

    result = block_intervals(counts, recall, block_size=4, baseline_counts=baseline)

    # Without the pair recall is 1, without the last block 0.5: around 2/3 the standard error is sqrt(5/72), t 12.7062.
    assert (result["blocks"], result["groups"]) == (3, 2)
    half = 12.7062 * (5 / 72) ** 0.5
    assert result["metrics"]["recall"] == pytest.approx([2 / 3 - half, 2 / 3 + half], abs=1e-4)
    assert result["change"]["recall"] == pytest.approx([2 / 3 - half, 2 / 3 + half], abs=1e-4)


@pytest.mark.parametrize(
    "counts",
    [
        block_of_chips(0, 1),
        {**block_of_chips(0, 1), **block_of_chips(4, 0)},
        {**block_of_chips(0, 1), "OAM-386408-220000-19.tif": {"actual": 0}},
        {name: {"actual": 0} for name in {**block_of_chips(0, 0), **block_of_chips(8, 0)}},
    ],
    ids=["one block", "two touching blocks", "a block whose removal leaves recall unscorable", "nothing to find"],
)
def test_block_intervals_give_none_without_a_jackknife(counts: dict[str, dict[str, int]]):
    result = block_intervals(counts, recall, block_size=4)

    assert result["metrics"] == result["change"] == {}
