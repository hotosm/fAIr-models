import importlib

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely import transform
from shapely.geometry import Polygon, box, mapping, shape

from models.open_ground_unet_resnet34.core.postprocess import area_m2, finalize_features


def geographic(geometry):
    return transform(
        geometry,
        Transformer.from_crs(32645, 4326, always_xy=True).transform,
        interleaved=False,
    )


def feature(geometry, class_id=0):
    return {
        "type": "Feature",
        "geometry": mapping(geographic(geometry)),
        "properties": {"class": class_id, "confidence": 0.9},
    }


def test_join_before_area_filter_and_no_maximum():
    x, y = 350000, 3070000
    a = feature(box(x, y, x + 20.48, y + 20.48))
    b = feature(box(x + 20.48, y, x + 40.96, y + 20.48))
    assert not finalize_features([a])["features"]
    result = finalize_features([a, b])["features"]
    assert len(result) == 1
    assert 830 < result[0]["properties"]["component_area_m2"] < 850
    assert len(finalize_features([feature(box(x, y, x + 200, y + 200))])["features"]) == 1


def test_no_bridge_across_gaps_or_classes():
    x, y = 350000, 3070000
    a = feature(box(x, y, x + 20, y + 20))
    b = feature(box(x + 20.08, y, x + 40.08, y + 20))
    assert not finalize_features([a, b])["features"]
    b = feature(box(x + 20, y, x + 40, y + 20), 3)
    assert not finalize_features([a, b])["features"]


def test_boundary_fragments_survive_until_finalization():
    x, y = 350000, 3070000
    first = box(x, y, x + 20, y + 20)
    batch = finalize_features([feature(first)], coverage=geographic(first))
    assert batch["features"][0]["properties"]["area_filter_pending"]
    assert batch["features"][0]["properties"]["simplify_tolerance_m"] == 0
    assert not finalize_features(batch["features"])["features"]
    second = feature(box(x + 20, y, x + 40, y + 20))
    final = finalize_features(batch["features"] + [second])["features"]
    assert len(final) == 1
    assert not final[0]["properties"]["area_filter_pending"]


def test_holes_overlap_and_clipping_area():
    x, y = 350000, 3070000
    outer = box(x, y, x + 50, y + 50)
    polygon = Polygon(outer.exterior.coords, [box(x + 10, y + 10, x + 20, y + 20).exterior.coords])
    f = feature(polygon)
    result = finalize_features([f, f])["features"][0]
    assert len(shape(result["geometry"]).interiors) == 1
    assert abs(result["properties"]["component_area_m2"] - area_m2(shape(f["geometry"]))) < 0.01
    assert not finalize_features([f], clip=geographic(box(x, y, x + 10, y + 10)))["features"]


def test_simplification_reduces_vertices_preserves_holes():
    x, y = 350000, 3070000
    upper = [(x + i, y + 40 + (0.04 if i % 2 else 0)) for i in range(41)]
    polygon = Polygon(
        [(x, y), (x + 40, y), *reversed(upper), (x, y)],
        [box(x + 10, y + 10, x + 20, y + 20).exterior.coords],
    )
    result = finalize_features([feature(polygon)])["features"][0]
    output = shape(result["geometry"])
    assert output.is_valid and len(output.interiors) == 1
    assert len(output.exterior.coords) < len(polygon.exterior.coords)
    assert result["properties"]["simplify_tolerance_m"] == 0.16


def test_predict_joins_separate_256_files(tmp_path):
    predict = importlib.import_module("models.open_ground_unet_resnet34.predict").predict

    class Session:
        def get_inputs(self):
            return [type("Input", (), {"name": "image"})()]

        def run(self, _, inputs):
            assert inputs["image"].shape == (1, 3, 256, 256)
            logits = np.zeros((1, 5, 256, 256), dtype=np.float32)
            logits[:, 0] = 10
            return [logits]

    for i in range(2):
        with rasterio.open(
            tmp_path / f"{i}.tif",
            "w",
            driver="GTiff",
            width=256,
            height=256,
            count=3,
            dtype="uint8",
            crs="EPSG:32645",
            transform=from_origin(350000 + i * 20.48, 3070000, 0.08, 0.08),
        ) as dst:
            dst.write(np.full((3, 256, 256), 100, dtype=np.uint8))
    result = predict(Session(), {"image": str(tmp_path)}, {"finalize_output": 1})
    assert len(result["features"]) == 1
    assert 830 < result["features"][0]["properties"]["component_area_m2"] < 850
    from models.open_ground_unet_resnet34.core.evaluation import evaluate

    class Dataset:
        paths = sorted(tmp_path.glob("*.tif"))

        def mask(self, path):
            return np.zeros((256, 256), dtype=np.uint8)

    metrics = evaluate(Session(), Dataset())
    assert metrics["candidate_open_ground_polygon_f1"] == 1
    assert metrics["candidate_open_ground_iou"] == 1


def test_missing_confidence_is_preserved():
    item = feature(box(350000, 3070000, 350050, 3070050))
    item["properties"] = {"class_id": 0, "class_name": "candidate_open_ground"}
    result = finalize_features([item])["features"][0]
    assert result["properties"]["confidence"] is None


def test_partial_chip_edges_survive_projection_roundoff():
    a = feature(box(350000, 3070000, 350020.48, 3070020.48))
    b = feature(box(350020.48, 3070005, 350030.48, 3070015))
    # Reprojection of different endpoint sets used to produce a microscopic gap.
    assert len(finalize_features([a, b], {0: 0}, 0, min_width_m=0)["features"]) == 1
    c = feature(box(350020.49, 3070005, 350030.49, 3070015))
    assert len(finalize_features([a, c], {0: 0}, 0, min_width_m=0)["features"]) == 2


def test_width_removes_long_strips_and_keeps_wide_ground_with_narrow_entrance():
    from shapely import union_all

    x, y = 350000, 3070000
    strip = feature(box(x, y, x + 100, y + 8))
    assert not finalize_features([strip])["features"]  # Area passes, width fails.
    ground = union_all([box(x, y, x + 30, y + 25), box(x + 30, y + 10, x + 80, y + 13)])
    kept = finalize_features([feature(ground)])["features"]
    assert len(kept) == 1 and kept[0]["properties"]["interior_width_m"] > 24
    assert shape(kept[0]["geometry"]).area > 0


def test_width_respects_holes_and_curved_narrow_regions():
    from shapely.geometry import LineString

    x, y = 350000, 3070000
    ring = box(x, y, x + 50, y + 50).difference(box(x + 5, y + 5, x + 45, y + 45))
    assert not finalize_features([feature(ring)])["features"]
    curved = LineString([(x, y), (x + 50, y), (x + 50, y + 50)]).buffer(4)
    assert not finalize_features([feature(curved)])["features"]


def test_width_is_applied_after_joining_and_after_batch_completion():
    x, y = 350000, 3070000
    left = box(x, y, x + 10, y + 50)
    right = box(x + 10, y, x + 20, y + 50)
    assert not finalize_features([feature(left)])["features"]
    assert len(finalize_features([feature(left), feature(right)])["features"]) == 1
    batch = finalize_features([feature(left)], coverage=geographic(left))
    assert batch["features"][0]["properties"]["width_filter_pending"]
    assert not finalize_features(batch["features"])["features"]
