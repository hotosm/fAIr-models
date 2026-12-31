import numpy as np
import pytest
from pyproj import Transformer
from shapely import transform, union_all
from shapely.geometry import box, shape

from models.open_ground_unet_resnet34.core.postprocess import finalize_features, trim_narrow_connections

FORWARD = Transformer.from_crs(32645, 4326, always_xy=True).transform
BACKWARD = Transformer.from_crs(4326, 32645, always_xy=True).transform


def feature(geometry, class_id=3):
    from shapely.geometry import mapping

    return dict(
        type="Feature",
        geometry=mapping(transform(geometry, FORWARD, interleaved=False)),
        properties=dict(class_id=class_id, confidence=0.9),
    )


def metric(feature):
    return transform(shape(feature["geometry"]), BACKWARD, interleaved=False)


def test_split_bridge_trim_tail_and_keep_hole():
    x, y = 500000, 3060000
    first = box(x, y, x + 40, y + 40).difference(box(x + 12, y + 12, x + 18, y + 18))
    second = box(x + 60, y, x + 100, y + 40)
    bridge = box(x + 40, y + 19, x + 60, y + 21)
    tail = box(x + 100, y + 19, x + 140, y + 21)
    ground = union_all([first, second, bridge, tail])
    source = feature(ground)
    assert len(finalize_features([source])["features"]) == 1
    output = finalize_features([source], simplify_m=0, connection_width_m=3)["features"]
    assert len(output) == 2
    retained = union_all([metric(f) for f in output])
    assert retained.intersection(box(x + 108, y + 18, x + 140, y + 22)).area < 1e-4
    assert retained.intersection(box(x + 46, y + 18, x + 54, y + 22)).area < 1e-4
    assert retained.intersection(box(x + 12, y + 12, x + 18, y + 18)).area < 1e-4
    assert retained.difference(ground).area < 1e-4
    assert retained.area > first.area + second.area - 30


def test_split_parts_must_pass_area_individually():
    x, y = 500000, 3060000
    ground = union_all([box(x, y, x + 20, y + 20), box(x + 40, y, x + 60, y + 20), box(x + 20, y + 9, x + 40, y + 11)])
    assert len(finalize_features([feature(ground)])["features"]) == 1
    assert not finalize_features([feature(ground)], connection_width_m=3)["features"]


def test_cleanup_deferred_until_batches_join():
    x, y = 500000, 3060000
    left, right = box(x, y, x + 12, y + 30), box(x + 12, y, x + 30, y + 30)
    coverage = transform(left, FORWARD, interleaved=False)
    batch = finalize_features([feature(left)], coverage=coverage, connection_width_m=3)
    assert len(batch["features"]) == 1
    assert batch["features"][0]["properties"]["connection_width_m"] == 0
    actual = finalize_features(batch["features"] + [feature(right)], connection_width_m=3)
    expected = finalize_features([feature(left), feature(right)], connection_width_m=3)
    assert metric(actual["features"][0]).symmetric_difference(metric(expected["features"][0])).area < 0.01


@pytest.mark.parametrize("width", [-1, np.nan, np.inf])
def test_invalid_cleanup_width(width):
    with pytest.raises(ValueError):
        finalize_features([], connection_width_m=width)
    with pytest.raises(ValueError):
        trim_narrow_connections(box(0, 0, 1, 1), width)


def test_shared_inference_controls_and_explicit_category_override():
    from models.open_ground_unet_resnet34.core.config import INFERENCE_DEFAULTS, settings

    options = settings({"confidence_threshold": 0.4, "min_area_m2": 600}, INFERENCE_DEFAULTS)
    assert options["review_confidence_threshold"] == 0.4
    assert options["review_min_area_m2"] == 600
    options = settings({"min_area_m2": 600, "review_min_area_m2": 800}, INFERENCE_DEFAULTS)
    assert options["review_min_area_m2"] == 800
