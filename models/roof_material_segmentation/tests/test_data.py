"""Approved annotations, target semantics and platform chips."""

import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box

from models.roof_material_segmentation.data import (
    ChipDirDataset,
    load_annotations,
    rasterize_targets,
    spatial_split_chips,
)


def labels_frame() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"class": [1, 2]}, geometry=[box(0, 0, 1, 1), box(2, 0, 3, 1)], crs=3857)


def test_load_classes_and_overlap() -> None:
    raw = labels_frame()
    assert load_annotations(raw)["class"].tolist() == [1, 2]
    raw.loc[1, "geometry"] = box(0.5, 0, 1.5, 1)
    with pytest.raises(ValueError, match="labels 0 and 1"):
        load_annotations(raw)
    dropped = load_annotations(raw, on_overlap="drop")
    assert len(dropped) == 1 and dropped.attrs["overlap_parts_dropped"] == 1
    with pytest.raises(ValueError, match="Cross-class"):
        load_annotations(raw.to_crs(4326))
    raw.loc[1, "class"] = 1
    assert len(load_annotations(raw)) == 2
    raw["class"] = [1, np.nan]
    assert load_annotations(raw)["class"].tolist() == [1]
    with pytest.raises(ValueError, match="`label` or `class`"):
        load_annotations(gpd.GeoDataFrame(geometry=raw.geometry))


@pytest.mark.parametrize("flag,nonroof", [(True, False), (True, True), (False, False), (False, True)])
def test_target_rules(flag: bool, nonroof: bool) -> None:
    labels = gpd.GeoDataFrame({"class": [2]}, geometry=[box(0, 1, 2, 2)], crs=3857)
    mask = np.array([[0, 1, 1], [0, 1, 1]], dtype=np.uint8)
    result = rasterize_targets(mask.shape, from_origin(0, 2, 1, 1), labels, mask, flag, nonroof)
    if flag:
        expected = [[0, 2, 255], [0, 255, 255]]
    else:
        fill = 0 if nonroof else 255
        expected = [[2, 2, fill], [fill, fill, fill]]
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


def test_spatial_split() -> None:
    names = [f"OAM-{x}-{y}-20.tif" for x in range(12) for y in range(8)]
    train, val = spatial_split_chips(names)
    assert (train, val) == spatial_split_chips(list(reversed(names)))
    assert set(train).isdisjoint(val) and set(train + val) == set(names)
    assert len(val) >= len(names) * 0.2

    def blocks(values):
        return {(int(n.split("-")[1]) // 4, int(n.split("-")[2]) // 4) for n in values}

    assert blocks(train).isdisjoint(blocks(val))
    with pytest.raises(ValueError, match="two blocks"):
        spatial_split_chips(names[:1])
    with pytest.raises(ValueError, match="Invalid OAM"):
        spatial_split_chips(["bad.tif"])
    with pytest.raises(ValueError, match="val_ratio"):
        spatial_split_chips(names, val_ratio=1)


def test_platform_label_property_gives_the_class() -> None:
    frame = gpd.GeoDataFrame(
        {"label": [1, 2], "roof:material": ["tin", "concrete"]},
        geometry=[box(0, 0, 1, 1), box(2, 0, 3, 1)],
        crs=3857,
    )
    assert load_annotations(frame)["class"].tolist() == [1, 2]


def test_platform_dataset_drops_conflicting_labels(tmp_path) -> None:
    path = tmp_path / "labels.geojson"
    gpd.GeoDataFrame({"label": [1, 2]}, geometry=[box(0, 0, 2, 2), box(1, 1, 3, 3)], crs=3857).to_file(path)
    with pytest.warns(UserWarning, match="Dropped 1 labels"):
        data = ChipDirDataset(tmp_path, path, names=[])
    assert data.labels["class"].tolist() == [1]
