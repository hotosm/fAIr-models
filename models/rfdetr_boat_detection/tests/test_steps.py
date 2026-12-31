from pathlib import Path

import mercantile
import numpy as np
import pytest
from shapely.geometry import shape

from .conftest import BOX_CXCYWH, X0, Y0, ZOOM, write_tile


def _expected_box(x_tile: int, y_tile: int, column: int = 0, row: int = 0) -> tuple[float, float, float, float]:
    """WGS84 bounds of the toy box in the 512 px window at `(row, column)` of a mosaic whose top-left tile is given."""
    west, _, east, north = mercantile.xy_bounds(x_tile, y_tile, ZOOM)
    resolution = (east - west) / 256
    cx, cy, w, h = BOX_CXCYWH
    x0, x1 = west + (column + (cx - w / 2) * 512) * resolution, west + (column + (cx + w / 2) * 512) * resolution
    y0, y1 = north - (row + (cy + h / 2) * 512) * resolution, north - (row + (cy - h / 2) * 512) * resolution
    (lon0, lat0), (lon1, lat1) = mercantile.lnglat(x0, y0), mercantile.lnglat(x1, y1)
    return lon0, lat0, lon1, lat1


def test_run_inference(two_by_two_tiles: Path, toy_model: Path) -> None:
    from models.rfdetr_boat_detection.pipeline import run_inference

    result = run_inference.entrypoint(
        model_uri=str(toy_model),
        input_images={"image": str(two_by_two_tiles)},
        inference_params={"confidence_threshold": 0.5},
    )

    assert len(result["features"]) == 1
    feature = result["features"][0]
    assert feature["properties"] == {"class": 1, "confidence": 0.9526}
    assert feature["geometry"]["type"] == "Polygon"
    assert shape(feature["geometry"]).bounds == pytest.approx(_expected_box(X0, Y0), abs=1e-9)


def test_confidence_threshold_drops_boxes_below_it(two_by_two_tiles: Path, toy_model: Path) -> None:
    from models.rfdetr_boat_detection.pipeline import run_inference

    result = run_inference.entrypoint(
        model_uri=str(toy_model),
        input_images={"image": str(two_by_two_tiles)},
        inference_params={"confidence_threshold": 0.96},
    )

    assert result["features"] == []


def test_predict_requires_a_confidence_threshold(two_by_two_tiles: Path, toy_model: Path) -> None:
    from fair.serve.base import load_session
    from models.rfdetr_boat_detection.predict import predict

    with pytest.raises(ValueError, match="confidence_threshold"):
        predict(load_session(str(toy_model)), {"image": str(two_by_two_tiles)}, {})


def test_predict_joins_tiles_into_overlapping_windows(tmp_path: Path, toy_model: Path) -> None:
    """5 x 5 tiles make a 1280 px mosaic: 3 x 3 windows at 0, 384 and 768 px, so the toy model finds 9 boxes, not 25."""
    from fair.serve.base import load_session
    from models.rfdetr_boat_detection.predict import predict

    for x in range(X0, X0 + 5):
        for y in range(Y0, Y0 + 5):
            write_tile(tmp_path, x, y)

    result = predict(load_session(str(toy_model)), {"image": str(tmp_path)}, {"confidence_threshold": 0.5})

    found = sorted(shape(f["geometry"]).bounds for f in result["features"])
    expected = sorted(_expected_box(X0, Y0, column, row) for row in (0, 384, 768) for column in (0, 384, 768))
    assert len(found) == 9
    for bounds, want in zip(found, expected, strict=True):
        assert bounds == pytest.approx(want, abs=1e-9)


def test_predict_keeps_tile_groups_that_do_not_touch_apart(tmp_path: Path, toy_model: Path) -> None:
    from fair.serve.base import load_session
    from models.rfdetr_boat_detection.predict import predict

    far = X0 + 100
    for x0 in (X0, far):
        for x in (x0, x0 + 1):
            for y in (Y0, Y0 + 1):
                write_tile(tmp_path, x, y)

    result = predict(load_session(str(toy_model)), {"image": str(tmp_path)}, {"confidence_threshold": 0.5})

    found = sorted(shape(f["geometry"]).bounds for f in result["features"])
    assert found == [pytest.approx(_expected_box(X0, Y0), abs=1e-9), pytest.approx(_expected_box(far, Y0), abs=1e-9)]


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts) -> None:
    from models.rfdetr_boat_detection import pipeline

    assert block_tile_counts(pipeline, "image") == [256, 96, 96, 36]


def test_nms_keeps_the_higher_score_of_two_overlapping_boxes() -> None:
    from models.rfdetr_boat_detection.predict import nms

    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [20, 20, 30, 30]], dtype=np.float32)
    scores = np.array([0.6, 0.9, 0.5], dtype=np.float32)

    assert nms(boxes, scores) == [1, 2]


def test_windows_end_at_the_image_edge() -> None:
    from models.rfdetr_boat_detection.predict import windows

    assert windows(512, 512) == [(0, 0)]
    assert windows(1280, 640) == [(r, c) for r in (0, 384, 768) for c in (0, 128)]


def test_preprocess_normalises_a_grey_window() -> None:
    from models.rfdetr_boat_detection.predict import MEAN, STD, preprocess

    batch = preprocess(np.full((512, 512, 3), 114, dtype=np.uint8))

    assert batch.shape == (1, 3, 560, 560)
    assert batch.dtype == np.float32
    for channel in range(3):
        assert batch[0, channel] == pytest.approx((114 / 255 - MEAN[channel]) / STD[channel], abs=1e-5)
