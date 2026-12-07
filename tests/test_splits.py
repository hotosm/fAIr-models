import mercantile
import pytest
from shapely.geometry import Polygon, box, shape

from fair.stac.splits import split_areas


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
