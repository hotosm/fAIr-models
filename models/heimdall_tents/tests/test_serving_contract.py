"""Serving boundary tests using synthetic pixels, never release samples."""

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from models.heimdall_tents.predict import predict, preprocess


class Session:
    def get_inputs(self):
        return [SimpleNamespace(name="image")]

    def run(self, _, values):
        assert values["image"].shape == (1, 3, 256, 256)
        x = np.zeros((1, 2, 256, 256), np.float32)
        x[:, 0] = 10
        x[:, 1, 80:100, 80:100] = 20
        return [x]


def chip(tmp_path, crs="EPSG:3857", width=256, name="OAM-1-1-20.tiff"):
    p = tmp_path / name
    with rasterio.open(
        p,
        "w",
        driver="GTiff",
        width=width,
        height=256,
        count=3,
        dtype="uint8",
        crs=crs,
        transform=from_origin(1000, 2000, 1, 1),
    ) as f:
        f.write(np.full((3, 256, width), 127, np.uint8))
    return p


def test_serving_import_rejects_training_modules():
    code = """import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'torch','zenml','mlflow'} or fullname.startswith(('fair.zenml','fair.client')):
   raise AssertionError('Training dependency attempted: '+fullname)
sys.meta_path.insert(0,Block())
from models.heimdall_tents.predict import predict,preprocess,postprocess
assert callable(predict) and callable(preprocess) and callable(postprocess)
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, timeout=20)


def test_projected_chip_to_wgs84_and_tiff(tmp_path):
    chip(tmp_path)
    out = predict(Session(), {"image": str(tmp_path)}, {"min_pixels": 1})
    f = out["features"][0]
    assert f["geometry"]["type"] == "Polygon"
    assert f["properties"]["class"] == 1
    assert 0.99 < f["properties"]["confidence"] <= 1
    xy = np.asarray(f["geometry"]["coordinates"][0])
    assert abs(xy[:, 0]).max() < 1 and abs(xy[:, 1]).max() < 1
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize(
    "params",
    [
        {"confidence_threshold": float("nan")},
        {"confidence_threshold": 1.1},
        {"min_pixels": 0},
        {"min_pixels": True},
        {"unknown": 1},
    ],
)
def test_invalid_params(tmp_path, params):
    p = chip(tmp_path)
    with pytest.raises(ValueError):
        predict(Session(), {"image": str(p)}, params)


def test_reject_size(tmp_path):
    p = chip(tmp_path, width=255)
    with pytest.raises(ValueError):
        preprocess(p)
    with pytest.raises(ValueError):
        predict(Session(), {"image": str(p)}, {})


def test_reject_missing_crs(tmp_path):
    p = chip(tmp_path, crs=None)
    with pytest.raises(ValueError):
        predict(Session(), {"image": str(p)}, {})


def test_nonfinite_model_output(tmp_path):
    p = chip(tmp_path)

    class Bad(Session):
        def run(self, *args):
            return [np.full((1, 2, 256, 256), np.nan)]

    with pytest.raises(ValueError):
        predict(Bad(), {"image": str(p)}, {})


def test_missing_chips(tmp_path):
    with pytest.raises(FileNotFoundError):
        predict(Session(), {"image": str(tmp_path)}, {})


def test_generic_fair_client_defaults(tmp_path):
    chip(tmp_path)
    images = {"image": str(tmp_path)}
    options = {"confidence_threshold": 0.5, "iou_threshold": 0.45, "min_class_value": 1}
    before = options.copy()
    result = predict(Session(), images, options)
    assert options == before
    assert result == predict(Session(), images, {"confidence_threshold": 0.5})
    assert len(result["features"]) == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"iou_threshold": 0.7},
        {"iou_threshold": float("nan")},
        {"iou_threshold": "0.45"},
        {"min_class_value": True},
        {"min_class_value": 2},
        {"min_class_value": 1.0},
        {"iou_threshold": 0.45, "min_class_value": 1, "unsupported": 1},
    ],
)
def test_unsupported_generic_parameters(tmp_path, bad):
    chip(tmp_path)
    with pytest.raises(ValueError):
        predict(Session(), {"image": str(tmp_path)}, bad)
