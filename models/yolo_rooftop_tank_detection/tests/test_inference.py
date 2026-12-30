"""Contracts for ONNX decoding (postprocess) and georeferenced prediction output (predict)."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


def _raw(boxes_scores: list[tuple[float, float, float, float, float]], anchors: int = 16) -> np.ndarray:
    """Build a `(1, 5, anchors)` single-class YOLO head output from `(cx, cy, w, h, score)` rows."""
    raw = np.zeros((1, 5, anchors), dtype=np.float32)
    for i, row in enumerate(boxes_scores):
        raw[0, :, i] = row
    return raw


class _StubSession:
    def __init__(self, raw: np.ndarray, size: int = 256) -> None:
        self._raw = raw
        self._size = size
        self.calls = 0

    def get_inputs(self) -> list[Any]:
        return [SimpleNamespace(name="images", shape=[1, 3, self._size, self._size])]

    def run(self, _names: Any, feeds: dict[str, Any]) -> list[Any]:
        assert feeds["images"].shape == (1, 3, self._size, self._size)
        assert feeds["images"].dtype == np.float32
        self.calls += 1
        return [self._raw]


def test_postprocess_filters_and_suppresses() -> None:
    from models.yolo_rooftop_tank_detection.predict import postprocess

    raw = _raw([(50, 50, 20, 20, 0.9), (51, 51, 20, 20, 0.8), (150, 150, 10, 10, 0.6), (200, 200, 10, 10, 0.1)])
    detections = postprocess(raw, confidence_threshold=0.25, iou_threshold=0.5)

    assert [round(d["confidence"], 2) for d in detections] == [0.9, 0.6]
    assert detections[0] == pytest.approx(
        {"x1": 40, "y1": 40, "x2": 60, "y2": 60, "class": 0, "confidence": 0.9}, rel=1e-5
    )


def test_default_nms_merges_double_boxes_on_one_tank() -> None:
    from models.yolo_rooftop_tank_detection.predict import postprocess

    raw = _raw([(50, 50, 20, 20, 0.9), (55, 50, 20, 20, 0.8)])  # IoU 0.6
    assert [round(d["confidence"], 2) for d in postprocess(raw)] == [0.9]


def test_postprocess_returns_empty_below_threshold() -> None:
    from models.yolo_rooftop_tank_detection.predict import postprocess

    assert postprocess(_raw([(50, 50, 20, 20, 0.2)]), confidence_threshold=0.5) == []


def test_preprocess_shape_and_range(toy_chips: Path) -> None:
    from models.yolo_rooftop_tank_detection.predict import preprocess

    tensor = preprocess(sorted(toy_chips.glob("*.tif"))[0], chip_size=128)
    assert tensor.shape == (1, 3, 128, 128)
    assert tensor.dtype == np.float32
    assert 0.0 <= tensor.min() <= tensor.max() <= 1.0


def test_non_8bit_chip_is_rejected(tmp_path: Path) -> None:
    import rasterio

    from models.yolo_rooftop_tank_detection.pipeline import _write_chip_png
    from models.yolo_rooftop_tank_detection.predict import preprocess

    chip = tmp_path / "OAM-1-2-21.tif"
    with rasterio.open(chip, "w", driver="GTiff", width=8, height=8, count=3, dtype="uint16") as dst:
        dst.write(np.full((3, 8, 8), 1000, dtype=np.uint16))

    with pytest.raises(ValueError, match="uint16"):
        preprocess(chip)
    with pytest.raises(ValueError, match="uint16"):
        _write_chip_png(chip, tmp_path / "chip.png")


def test_predict_georeferences_boxes(toy_chips: Path) -> None:
    import rasterio

    from models.yolo_rooftop_tank_detection.predict import predict

    session = _StubSession(_raw([(64, 64, 32, 32, 0.9)]))
    result = predict(session, {"image": str(toy_chips)}, {"confidence_threshold": 0.5})

    chips = sorted(toy_chips.glob("*.tif"))
    assert result["type"] == "FeatureCollection"
    assert len(result["features"]) == len(chips) == session.calls
    feature = result["features"][0]
    assert feature["properties"] == {"class": 1, "confidence": 0.9}
    ring = feature["geometry"]["coordinates"][0]
    assert feature["geometry"]["type"] == "Polygon" and len(ring) == 5 and ring[0] == ring[-1]

    with rasterio.open(chips[0]) as src:
        west, north = src.transform * (48, 48)
        east, south = src.transform * (80, 80)
    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
    assert min(xs) == pytest.approx(west) and max(xs) == pytest.approx(east)
    assert min(ys) == pytest.approx(south) and max(ys) == pytest.approx(north)


def test_predict_requires_confidence_threshold(toy_chips: Path) -> None:
    from models.yolo_rooftop_tank_detection.predict import predict

    with pytest.raises(ValueError, match="confidence_threshold"):
        predict(_StubSession(_raw([])), {"image": str(toy_chips)}, {})


def test_predict_validates_against_stac_item(toy_chips: Path, model_dir: Path) -> None:
    import pystac

    from fair.stac.validators import validate_predictions_geojson
    from models.yolo_rooftop_tank_detection.predict import predict

    result = predict(
        _StubSession(_raw([(64, 64, 32, 32, 0.9)])), {"image": str(toy_chips)}, {"confidence_threshold": 0.5}
    )
    item = pystac.Item.from_file(str(model_dir / "stac-item.json"))
    assert validate_predictions_geojson(result, item) == []
