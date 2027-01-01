"""Check the fAIr inference contract on a georeferenced RGB chip."""

from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin

from models.heimdall_tents.predict import postprocess, predict, preprocess


class Session:
    def get_inputs(self):
        return [SimpleNamespace(name="image")]

    def run(self, _, inputs):
        assert inputs["image"].shape == (1, 3, 256, 256)
        logits = np.zeros((1, 2, 256, 256), dtype=np.float32)
        logits[:, 0] = 8
        logits[:, 1, 40:60, 50:70] = 16
        logits[:, 1, 100, 100] = 16
        return [logits]


def test_fair_entry_points_emit_georeferenced_tent(tmp_path):
    chip = tmp_path / "OAM-1-1-20.tif"
    with rasterio.open(
        chip,
        "w",
        driver="GTiff",
        width=256,
        height=256,
        count=3,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(0, 1, 0.001, 0.001),
    ) as output:
        output.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        output.write(np.full((3, 256, 256), 128, dtype=np.uint8))

    tensor = preprocess(chip)
    assert tensor.shape == (1, 3, 256, 256)
    assert tensor.dtype == np.float32
    logits = Session().run(None, {"image": tensor})[0]
    assert postprocess(logits).sum() == 401

    result = predict(Session(), {"image": str(tmp_path)}, {"confidence_threshold": 0.5})
    assert result["type"] == "FeatureCollection"
    assert len(result["features"]) == 1
    unfiltered = predict(Session(), {"image": str(tmp_path)}, {"confidence_threshold": 0.5, "min_pixels": 1})
    assert len(unfiltered["features"]) == 2
    assert result["features"][0]["properties"]["class"] == 1
    assert result["features"][0]["geometry"]["type"] == "Polygon"
    assert 0.99 < result["features"][0]["properties"]["confidence"] <= 1
    ring = result["features"][0]["geometry"]["coordinates"][0]
    bounds = [
        min(point[0] for point in ring),
        min(point[1] for point in ring),
        max(point[0] for point in ring),
        max(point[1] for point in ring),
    ]
    np.testing.assert_allclose(bounds, [0.05, 0.94, 0.07, 0.96], atol=1e-7)

    assert postprocess(logits, confidence_threshold=0.0).sum() == 256 * 256
    wide_open = predict(Session(), {"image": str(tmp_path)}, {"confidence_threshold": 0.0})
    assert len(wide_open["features"]) == 1
    assert wide_open["features"][0]["geometry"]["type"] == "Polygon"


def test_preprocess_respects_tagged_rgb_band_order(tmp_path):
    chip = tmp_path / "OAM-2-1-20.tif"
    with rasterio.open(
        chip,
        "w",
        driver="GTiff",
        width=256,
        height=256,
        count=3,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(0, 1, 0.001, 0.001),
    ) as output:
        output.colorinterp = (ColorInterp.blue, ColorInterp.red, ColorInterp.green)
        values = np.empty((3, 256, 256), dtype=np.uint8)
        values[0], values[1], values[2] = 30, 10, 20
        output.write(values)
    from models.heimdall_tents.model.core import preprocess_rgb

    expected = preprocess_rgb(np.broadcast_to(np.asarray([10, 20, 30], dtype=np.uint8), (256, 256, 3)))[np.newaxis]
    assert np.array_equal(preprocess(chip), expected)
