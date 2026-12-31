import importlib
import json
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np
import pytest

PACKAGE = "models.open_ground_unet_resnet34"


def test_sample_is_real_oem():
    import geopandas as gpd

    sample = Path(__file__).parents[1] / "sample"
    provenance = json.loads((sample / "provenance.json").read_text())
    assert {source["image"] for source in provenance["sources"]} == {
        "chiangmai_1.tif",
        "chiangmai_2.tif",
        "chiangmai_3.tif",
    }
    assert all(source["image_sha256"] and source["label_sha256"] for source in provenance["sources"])
    assert sum(p.stat().st_size for p in sample.iterdir() if p.is_file()) <= 5 * 1024 * 1024
    assert set(gpd.read_parquet(sample / "labels.parquet")["class"]) <= {
        "candidate_open_ground",
        "agriculture",
        "tree",
        "pavement",
        "other",
    }


def test_split_dataset(sample_data, split_info, telemetry):
    info = telemetry.split_dataset.entrypoint({"image": str(sample_data["chips"])}, str(sample_data["labels"]), {})
    assert info == split_info
    telemetry.log_metadata.assert_called_with(metadata={"fair/split": info})


def test_spatial_blocks_do_not_leak(split_info):
    from fair.stac.splits import chip_tile, spatial_split

    train = [chip_tile(name) for name in split_info["train_chip_names"]]
    val = [chip_tile(name) for name in split_info["val_chip_names"]]
    test = [chip_tile(name) for name in split_info["test_chip_names"]]
    for held_out in test:
        assert all(
            max(abs(tile.x - held_out.x), abs(tile.y - held_out.y)) > split_info["gap_tiles"] for tile in train + val
        )
    assert set(split_info["train_chip_names"]).isdisjoint(split_info["val_chip_names"])
    assert sum(split_info[f"{part}_count"] for part in ("train", "val", "test")) + split_info["left_out_count"] == 161
    assert split_info["class_shares"] and "None" not in split_info["class_shares"]
    with pytest.raises(ValueError, match="can't fill"):
        spatial_split(["OAM-1-1-19.tif", "OAM-2-1-19.tif"], 0.2, 0.1, 42)


def test_evaluation_requires_independent_test_chips(sample_data, split_info, base_weights, telemetry):
    missing = {key: value for key, value in split_info.items() if key != "test_chip_names"}
    overlapping = dict(split_info, test_chip_names=split_info["val_chip_names"])
    for invalid in (missing, overlapping):
        with pytest.raises(ValueError):
            telemetry.evaluate_model.entrypoint(
                base_weights.read_bytes(),
                {"image": str(sample_data["chips"])},
                str(sample_data["labels"]),
                {},
                invalid,
                str(base_weights),
            )


def test_partial_labels_are_excluded_from_object_scoring(sample_data, split_info, onnx_bytes, monkeypatch):
    import onnxruntime as ort

    from models.open_ground_unet_resnet34.core import evaluation
    from models.open_ground_unet_resnet34.core.dataset import ChipDataset

    data = ChipDataset(sample_data["chips"], sample_data["labels"], split_info["test_chip_names"])
    original_mask = data.mask

    def partial_mask(path):
        mask = original_mask(path).copy()
        mask[::2, ::2] = 255
        return mask

    monkeypatch.setattr(data, "mask", partial_mask)

    def reject_polygons(*args, **kwargs):
        raise AssertionError("Partially annotated chips must not enter object scoring")

    monkeypatch.setattr(evaluation, "polygons", reject_polygons)
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    metrics = evaluation.evaluate(session, data)
    assert np.isfinite(metrics["pixel_accuracy"])


def test_real_labels_roundtrip(datasets):
    from models.open_ground_unet_resnet34.core.config import IGNORE

    values = set()
    for data in datasets:
        for path in data.paths:
            mask = data.mask(path)
            assert set(np.unique(mask)) <= {0, 1, 2, 3, 4, IGNORE}
            values.update(np.unique(mask))
    assert 0 in values and len(values - {IGNORE}) >= 3


def test_partial_annotations_do_not_become_class_zero(sample_data, split_info, tmp_path):
    from models.open_ground_unet_resnet34.core.dataset import ChipDataset

    original = json.loads((sample_data["labels"] / "labels.geojson").read_text())
    original["features"] = original["features"][:1]
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps(original))
    data = ChipDataset(sample_data["chips"], labels, split_info["train_chip_names"])
    assert any(np.any(data.mask(path) == 255) for path in data.paths)


def test_checkpoint_has_no_training_records(base_weights):
    import torch

    from models.open_ground_unet_resnet34.core.model import load_model

    payload = torch.load(base_weights, map_location="cpu", weights_only=True)
    assert set(payload) == {"state_dict", "architecture", "schema_id", "class_names"}
    assert load_model(base_weights).training is False


def test_training_keeps_base_when_validation_does_not_improve(base_weights, datasets, monkeypatch):
    import torch

    from models.open_ground_unet_resnet34.core import training
    from models.open_ground_unet_resnet34.core.model import load_model

    monkeypatch.setattr(training, "score_model", lambda *args: {"loss": 1.0, "candidate_iou": 1.0})
    train, val = datasets
    result, history = training.fit(base_weights, train, val, {"epochs": 1, "samples_per_epoch": 1, "batch_size": 1})
    before, after = (
        load_model(base_weights).state_dict(),
        load_model(result).state_dict(),
    )
    assert all(torch.equal(before[key], after[key]) for key in before)
    assert len(history["train_loss"]) == 1


def test_train_model(sample_data, split_info, base_weights, telemetry):
    from models.open_ground_unet_resnet34.core.model import load_model

    result = telemetry.train_model.entrypoint(
        {"image": str(sample_data["chips"])},
        str(sample_data["labels"]),
        str(base_weights),
        {"epochs": 1, "samples_per_epoch": 2},
        split_info,
        5,
    )
    assert isinstance(result, bytes)
    load_model(result)
    telemetry.log_loss_history.assert_called_once()


def test_evaluate_model(sample_data, split_info, base_weights, telemetry):
    metrics = telemetry.evaluate_model.entrypoint(
        base_weights.read_bytes(),
        {"image": str(sample_data["chips"])},
        str(sample_data["labels"]),
        {},
        split_info,
        str(base_weights),
    )
    assert "candidate_open_ground_polygon_f1" in metrics
    assert all(np.isfinite(value) and 0 <= value <= 1 for value in metrics.values())
    assert telemetry.log_baseline_metrics.call_args.args[0] == metrics
    telemetry.log_metric_intervals.assert_called_once()


def test_export_onnx(onnx_bytes, base_weights, datasets):
    import onnx
    import onnxruntime as ort
    import torch

    from models.open_ground_unet_resnet34.core.model import load_model

    onnx.checker.check_model(onnx.load_from_string(onnx_bytes))
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    model = load_model(base_weights)
    for batch in (1, 2):
        image = np.stack([datasets[0][i][0].numpy() for i in range(batch)])
        with torch.inference_mode():
            expected = model(torch.from_numpy(image)).numpy()
        actual = np.asarray(session.run(None, {"image": image})[0])
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)


def test_export_step(base_weights, telemetry):
    import onnx

    result = telemetry.export_onnx.entrypoint(base_weights.read_bytes())
    onnx.checker.check_model(onnx.load_from_string(result))


def test_run_inference(sample_data, onnx_bytes, tmp_path, telemetry):
    from unittest.mock import patch

    import onnxruntime as ort

    from models.open_ground_unet_resnet34.predict import predict

    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(onnx_bytes)
    inputs = {"image": str(sample_data["chips"])}
    params = {"confidence_threshold": 0.0, "review_confidence_threshold": 0.0}
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    with patch("fair.serve.base.load_session", return_value=session):
        actual = telemetry.run_inference.entrypoint(str(model_path), inputs, params)
    assert len(actual["features"]) == len(predict(session, inputs, params)["features"])


def test_serving_imports_no_training_framework():
    code = (
        f"import sys; sys.path.append({sysconfig.get_path('purelib')!r}); "
        f"import importlib; importlib.import_module('{PACKAGE}.predict'); "
        "assert not ({'torch','zenml','mlflow'} & sys.modules.keys())"
    )
    result = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_empty_and_invalid_predictions():
    module = importlib.import_module(PACKAGE + ".predict")
    probabilities = module.postprocess(np.zeros((1, 5, 256, 256), dtype=np.float32))
    np.testing.assert_allclose(probabilities.sum(1), 1.0)
    with pytest.raises(ValueError, match="shape"):
        module.postprocess(np.zeros((1, 6, 256, 256)))
    from models.open_ground_unet_resnet34.core.config import INFERENCE_DEFAULTS, settings

    with pytest.raises(ValueError):
        settings({"confidence_threshold": float("nan")}, INFERENCE_DEFAULTS)


def test_object_matching_is_one_to_one():
    from shapely.geometry import box

    from models.open_ground_unet_resnet34.core.evaluation import object_counts

    square = box(0, 0, 1, 1)
    assert object_counts([square], [square, square]).tolist() == [1, 1, 0]


def test_block_ownership_preserves_joined_ground(sample_data, monkeypatch):
    import shutil
    from types import SimpleNamespace

    from shapely.geometry import shape

    from fair.inference import predict_in_blocks
    from models.open_ground_unet_resnet34.core.postprocess import finalize_features
    from models.open_ground_unet_resnet34.predict import predict, predict_fragments

    if sys.platform == "win32":

        def copy_tiles(by_key, keys, target):
            target.mkdir(parents=True)
            for key in keys:
                for path in by_key[key]:
                    shutil.copyfile(path, target / path.name)
            return str(target)

        monkeypatch.setattr("fair.inference._link", copy_tiles)

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="image")]

        def run(self, _outputs, inputs):
            logits = np.zeros((1, 5, 256, 256), dtype=np.float32)
            logits[:, 0] = 10
            return [logits]

    inputs = {"image": str(sample_data["chips"])}
    fragments = predict_in_blocks(predict_fragments, Session(), inputs, {}, block_size=4, stride=2)
    actual = finalize_features(fragments["features"])
    expected = predict(Session(), inputs, {})
    assert len(actual["features"]) == len(expected["features"]) == 1
    first = shape(actual["features"][0]["geometry"])
    second = shape(expected["features"][0]["geometry"])
    assert first.symmetric_difference(second).area < 1e-12


def test_training_loss_ignores_unknown_pixels():
    import torch

    from models.open_ground_unet_resnet34.core.training import criterion

    logits = torch.randn(1, 5, 2, 2, requires_grad=True)
    target = torch.tensor([[[0, 1], [3, 255]]])
    loss = criterion(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.count_nonzero(logits.grad[:, :, 1, 1]) == 0
    assert criterion(logits.detach(), torch.full_like(target, 255)) is None


def test_rgb_alpha_tiles_preserve_unknown_pixels(sample_data, tmp_path):
    import rasterio
    from rasterio.enums import ColorInterp
    from rasterio.windows import Window

    from models.open_ground_unet_resnet34.predict import chip_paths, read_window

    with rasterio.open(chip_paths(sample_data["chips"])[0]) as source:
        rgb = source.read([1, 2, 3])
        profile = source.profile.copy()
        alpha = source.dataset_mask()
    alpha[:, :16] = 0
    path = tmp_path / "rgba.tif"
    profile.update(count=4, compress="deflate")
    with rasterio.open(path, "w", **profile) as target:
        target.write(rgb, indexes=[1, 2, 3])
        target.write(alpha, 4)
        target.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha)
    with rasterio.open(path) as source:
        image, valid = read_window(source, Window.from_slices((0, 256), (0, 256)))
    assert image.shape == (1, 3, 256, 256)
    np.testing.assert_array_equal(valid, alpha > 0)


def test_shared_detection_controls_do_not_change_raster_settings():
    from models.open_ground_unet_resnet34.core.config import INFERENCE_DEFAULTS, TRAINING_DEFAULTS, settings

    shared = {"confidence_threshold": 0.5, "iou_threshold": 0.45, "min_class_value": 1}
    expected = settings({"confidence_threshold": 0.5}, INFERENCE_DEFAULTS)
    assert settings(shared, INFERENCE_DEFAULTS) == expected
    with pytest.raises(ValueError, match="Unknown parameters"):
        settings({"confidence_thresold": 0.5}, INFERENCE_DEFAULTS)
    with pytest.raises(ValueError, match="Unknown parameters"):
        settings({"iou_threshold": 0.45}, TRAINING_DEFAULTS)


def test_prediction_accepts_ci_smoke_parameters(sample_data, onnx_bytes):
    import onnxruntime as ort

    from models.open_ground_unet_resnet34.predict import chip_paths, predict

    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    inputs = {"image": str(chip_paths(sample_data["chips"])[0])}
    expected = predict(session, inputs, {"confidence_threshold": 0.5})
    actual = predict(session, inputs, {"confidence_threshold": 0.5, "iou_threshold": 0.45, "min_class_value": 1})
    assert actual == expected
