"""Focused contracts for the published classifier and grid prediction output."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mercantile
import numpy as np
import pytest

from fair.stac.splits import chip_tile


class _StubSession:
    """Small ONNX Runtime stand-in with a fixed two-class probability vector."""

    def __init__(self, probabilities: list[float]) -> None:
        self._probabilities = np.asarray([probabilities], dtype=np.float32)
        self.batches: list[np.ndarray] = []

    def get_inputs(self) -> list[Any]:
        return [SimpleNamespace(name="input")]

    def run(self, _output_names: Any, feeds: dict[str, Any]) -> list[Any]:
        self.batches.append(feeds["input"])
        return [self._probabilities]


def _probabilities_for_waste_confidence(waste_confidence: float) -> list[float]:
    from models.yolo_swag_waste_grid_segmentation.predict import CLASS_NAMES

    probabilities = [1.0 - waste_confidence, waste_confidence]
    waste_index = CLASS_NAMES.index("waste")
    return probabilities if waste_index == 1 else list(reversed(probabilities))


def test_predict_returns_unique_wgs84_polygons(toy_chips: Path) -> None:
    """Prediction turns each grid cell into one valid GeoJSON polygon."""
    from models.yolo_swag_waste_grid_segmentation.predict import predict

    session = _StubSession(_probabilities_for_waste_confidence(0.9))
    predictions = predict(session, {"image": str(toy_chips)}, {"confidence_threshold": 0.5})

    assert predictions["type"] == "FeatureCollection"
    assert predictions["features"]
    cells = [json.dumps(feature["geometry"]) for feature in predictions["features"]]
    assert len(cells) == len(set(cells))
    feature = predictions["features"][0]
    ring = feature["geometry"]["coordinates"][0]
    assert feature["geometry"]["type"] == "Polygon"
    assert len(ring) == 5
    assert ring[0] == ring[-1]


@pytest.mark.parametrize(
    ("waste_confidence", "expected_classes"),
    [(0.1, set()), (0.5, {1}), (0.9, {1})],
)
def test_predict_returns_only_waste_cells_at_or_above_threshold(
    toy_chips: Path,
    waste_confidence: float,
    expected_classes: set[int],
) -> None:
    from models.yolo_swag_waste_grid_segmentation.predict import predict

    session = _StubSession(_probabilities_for_waste_confidence(waste_confidence))
    predictions = predict(session, {"image": str(toy_chips)}, {"confidence_threshold": 0.5})

    assert predictions["type"] == "FeatureCollection"
    assert {feature["properties"]["class"] for feature in predictions["features"]} == expected_classes
    assert all(feature["properties"]["confidence"] == waste_confidence for feature in predictions["features"])


def test_predict_clips_grid_to_bbox(toy_chips: Path) -> None:
    """A western-half request bbox drops the eastern grid cells."""
    from models.yolo_swag_waste_grid_segmentation.predict import predict

    session = _StubSession(_probabilities_for_waste_confidence(0.9))
    params = {"confidence_threshold": 0.5}

    full = predict(session, {"image": str(toy_chips)}, params)
    tiles = sorted(chip_tile(chip.name) for chip in toy_chips.glob("OAM-*.tif"))
    west, south, _, north = mercantile.bounds(tiles[0])
    east = mercantile.bounds(tiles[len(tiles) // 2 - 1]).east
    clipped = predict(session, {"image": str(toy_chips)}, params, bbox=[west, south, east, north])

    full_cells = {json.dumps(feature["geometry"]) for feature in full["features"]}
    clipped_cells = {json.dumps(feature["geometry"]) for feature in clipped["features"]}
    assert 0 < len(clipped_cells) < len(full_cells)
    assert clipped_cells <= full_cells

    def max_longitude(collection: dict) -> float:
        return max(pt[0] for f in collection["features"] for pt in f["geometry"]["coordinates"][0])

    assert max_longitude(clipped) < max_longitude(full)


def test_predict_on_part_of_the_area_returns_cells_of_the_whole_area(toy_chips: Path, tmp_path: Path) -> None:
    """Offline prediction runs block by block, so cells from a block line up with those of the whole area."""
    from models.yolo_swag_waste_grid_segmentation.predict import predict

    for chip in sorted(toy_chips.glob("OAM-*.tif"))[1:]:
        (tmp_path / chip.name).symlink_to(chip)
    session = _StubSession(_probabilities_for_waste_confidence(0.9))
    params = {"confidence_threshold": 0.5}

    whole = {json.dumps(f["geometry"]) for f in predict(session, {"image": str(toy_chips)}, params)["features"]}
    part = {json.dumps(f["geometry"]) for f in predict(session, {"image": str(tmp_path)}, params)["features"]}

    assert part
    assert part < whole


def test_predict_requires_a_confidence_threshold(toy_chips: Path) -> None:
    """Inference rejects an ambiguous request without a confidence threshold."""
    from models.yolo_swag_waste_grid_segmentation.predict import predict

    with pytest.raises(ValueError, match="confidence_threshold"):
        predict(_StubSession(_probabilities_for_waste_confidence(0.9)), {"image": str(toy_chips)}, {})


def test_predict_removes_its_mosaic(toy_chips: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tempfile

    from models.yolo_swag_waste_grid_segmentation.predict import predict

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    predict(
        _StubSession(_probabilities_for_waste_confidence(0.9)), {"image": str(toy_chips)}, {"confidence_threshold": 0.5}
    )

    assert not list(tmp_path.glob("yolo_cls_mosaic_*"))


def test_build_mosaic_merges_rgba_and_rgb_chips_into_rgb(tmp_path: Path) -> None:
    import rasterio
    from rasterio.transform import from_origin

    from models.yolo_swag_waste_grid_segmentation.grid import build_mosaic

    chip_paths = []
    for index, band_count in enumerate([4, 3]):
        chip_path = tmp_path / f"chip-{index}.tif"
        with rasterio.open(
            chip_path,
            "w",
            driver="GTiff",
            width=8,
            height=8,
            count=band_count,
            dtype="uint8",
            crs="EPSG:3857",
            transform=from_origin(index * 8, 8, 1, 1),
        ) as chip:
            chip.write(np.full((band_count, 8, 8), 100 + index, dtype="uint8"))
        chip_paths.append(chip_path)

    with rasterio.open(build_mosaic(chip_paths)) as mosaic:
        assert mosaic.count == 3
        assert mosaic.width == 16
        assert mosaic.read(1)[0, 0] == 100
        assert mosaic.read(1)[0, 15] == 101
