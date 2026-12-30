"""predict, preprocess and postprocess on a toy chip with a stubbed ONNX session."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from models.ltdetr_pothole.predict import POTHOLE_VALUE, postprocess, predict, preprocess


class _CornerBoxSession:
    """Reports one box of 0.1 window width centred 0.15 window widths from the top left corner, with logit 5."""

    def run(self, _outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert feeds["images"].shape == (1, 3, 1024, 1024)
        logits, boxes = np.full((1, 300, 1), -10.0, dtype=np.float32), np.zeros((1, 300, 4), dtype=np.float32)
        logits[0, 0, 0] = 5.0
        boxes[0, 0] = [0.15, 0.15, 0.1, 0.1]
        return [logits, boxes]


@pytest.fixture
def one_chip(tmp_path: Path, toy_chips: Path) -> Path:
    chip = sorted(toy_chips.glob("OAM-*.tif"))[0]
    shutil.copy(chip, tmp_path / chip.name)
    return tmp_path


def test_predict_returns_a_box_polygon_with_the_declared_class_value_and_confidence(one_chip: Path) -> None:
    import mercantile
    from shapely.geometry import box, shape

    result = predict(_CornerBoxSession(), {"image": str(one_chip)}, {"confidence_threshold": 0.35})

    [feature] = result["features"]
    assert feature["properties"]["class"] == POTHOLE_VALUE
    assert feature["properties"]["confidence"] == pytest.approx(1 / (1 + np.exp(-5.0)))
    _, x, y, zoom = next(one_chip.glob("OAM-*.tif")).stem.split("-")
    assert box(*mercantile.bounds(int(x), int(y), int(zoom))).contains(shape(feature["geometry"]))


def test_predict_drops_boxes_below_the_confidence_threshold(one_chip: Path) -> None:
    result = predict(_CornerBoxSession(), {"image": str(one_chip)}, {"confidence_threshold": 0.999})

    assert result["features"] == []


def test_predict_rejects_a_folder_without_geotiffs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no GeoTIFF"):
        predict(_CornerBoxSession(), {"image": str(tmp_path)}, {"confidence_threshold": 0.35})


def test_preprocess_resamples_a_chip_to_2_cm_and_scales_it_to_0_1(tmp_path: Path, toy_chips: Path) -> None:
    import mercantile
    import rasterio

    with rasterio.open(sorted(toy_chips.glob("OAM-*.tif"))[0]) as src:
        profile = src.profile
        west, south, east, north = src.bounds
    latitude = mercantile.lnglat((west + east) / 2, (south + north) / 2).lat
    chip_metres = (north - south) * np.cos(np.radians(latitude))
    values = (255, 128, 0)
    chip = tmp_path / "bands.tif"
    with rasterio.open(chip, "w", **profile) as dst:
        dst.write(np.stack([np.full((profile["height"], profile["width"]), v, dtype=np.uint8) for v in values]))

    tensor = preprocess(chip)

    side = round(chip_metres / 0.02)
    assert tensor.dtype == np.float32
    assert tensor.shape == (1, 3, 1024, 1024)
    for channel, value in enumerate(values):
        np.testing.assert_allclose(tensor[0, channel, 2 : side - 2, 2 : side - 2], value / 255, atol=1e-6)
    assert not tensor[0, :, side + 2 :, :].any()


def test_postprocess_turns_normalised_centre_boxes_into_window_pixel_corners() -> None:
    logits = np.zeros((1, 300, 1), dtype=np.float32)
    boxes = np.zeros((1, 300, 4), dtype=np.float32)
    boxes[0, 0] = [0.5, 0.5, 0.25, 0.25]

    pixel_boxes, scores = postprocess([logits, boxes])

    np.testing.assert_allclose(pixel_boxes[0], [384, 384, 640, 640])
    np.testing.assert_allclose(scores, 0.5)


def test_postprocess_keeps_the_higher_scoring_of_two_near_identical_boxes() -> None:
    logits = np.full((1, 300, 1), -10.0, dtype=np.float32)
    boxes = np.zeros((1, 300, 4), dtype=np.float32)
    logits[0, 0, 0], logits[0, 1, 0] = 4.0, 5.0
    boxes[0, 0] = [0.5, 0.5, 0.25, 0.25]
    boxes[0, 1] = [0.501, 0.5, 0.25, 0.25]

    pixel_boxes, scores = postprocess([logits, boxes])

    near_centre = (pixel_boxes[:, 0] > 300) & (pixel_boxes[:, 0] < 400)
    np.testing.assert_allclose(scores[near_centre], [1 / (1 + np.exp(-5.0))], rtol=1e-6)
