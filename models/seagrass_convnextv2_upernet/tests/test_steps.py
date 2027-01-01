"""The fAIr step contracts, the ONNX export and the serving path of the seagrass model."""

import contextlib
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime
import pytest
import torch
from ss_hot.dataset import spatial_split
from ss_hot.evaluate import score_model
from ss_hot.export import INPUT_NAME, OUTPUT_NAME, build_model
from ss_hot.params import MODEL_GSD_M
from ss_hot.tiles import chip_scale

from models.seagrass_convnextv2_upernet import pipeline

METRICS = {"seagrass_iou", "seagrass_f1", "seagrass_precision", "seagrass_recall", "mean_iou"}
TRAIN_PARAMS = {"epochs": 1, "batch_size": 2, "warmup_steps": 0}


@pytest.fixture(scope="module")
def base_weights(tmp_path_factory) -> str:
    """A randomly initialised model in the checkpoint format (no download)."""
    path = tmp_path_factory.mktemp("weights") / "base.pt"
    torch.save(build_model().state_dict(), path)
    return str(path)


@pytest.fixture(scope="module")
def split(toy_chips, toy_labels):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "log_metadata", lambda **kwargs: None)
        return pipeline.split_dataset.entrypoint({"image": str(toy_chips)}, str(toy_labels), {})


LOSS_HISTORY: list[tuple[list[float], list[float]]] = []


@pytest.fixture(scope="module")
def trained(toy_chips, toy_labels, split, base_weights) -> bytes:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "mlflow_training_context", lambda *args: contextlib.nullcontext())
        patch.setattr(pipeline, "log_loss_history", lambda train, val: LOSS_HISTORY.append((train, val)))
        import mlflow

        patch.setattr(mlflow, "log_metric", lambda *args, **kwargs: None)
        return pipeline.train_model.entrypoint(
            {"image": str(toy_chips)}, str(toy_labels), base_weights, TRAIN_PARAMS, split
        )


def _blocks(names):
    """The (x // 4, y // 4) block of each chip: the unit the split keeps together."""
    return {(int(x) // 4, int(y) // 4) for x, y in (name.split("-")[1:3] for name in names)}


def test_split_dataset(split):
    assert split["train_count"] == split["val_count"] == 2
    assert set(split["train_chip_names"]).isdisjoint(split["val_chip_names"])
    assert _blocks(split["train_chip_names"]).isdisjoint(_blocks(split["val_chip_names"]))
    train, val = spatial_split(["OAM-0-0-23.tif", "OAM-1-0-23.tif"], 0.2, 42)
    assert not train or not val  # one block cannot be split


def test_split_needs_two_blocks(tmp_path, toy_chips, toy_labels):
    one_block = tmp_path / "chips"
    one_block.mkdir()
    for chip in sorted(Path(toy_chips).glob("*.tif"))[:2]:
        (one_block / chip.name).write_bytes(chip.read_bytes())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "log_metadata", lambda **kwargs: None)
        with pytest.raises(ValueError, match="at least two blocks"):
            pipeline.split_dataset.entrypoint({"image": str(one_block)}, str(toy_labels), {})


def test_downloaded_jpeg_chip_keeps_its_crs(tmp_path, toy_chips):
    # fAIr writes OAM chips as JPEG named .tif, georeferenced only in a GDAL .aux.xml sidecar
    import rasterio
    import rasterio.shutil

    from fair.utils.data import list_files
    from models.seagrass_convnextv2_upernet.predict import CHIP_PATTERN

    remote, local = tmp_path / "remote", tmp_path / "local"
    remote.mkdir()
    local.mkdir()
    chip = sorted(Path(toy_chips).glob("*.tif"))[0]
    rasterio.shutil.copy(chip, remote / chip.name, driver="JPEG")
    assert (remote / f"{chip.name}.aux.xml").exists()
    for href in list_files(str(remote), CHIP_PATTERN):  # what chips_dir downloads from s3
        (local / Path(href).name).write_bytes(Path(href).read_bytes())
    with rasterio.open(local / chip.name) as src:
        assert src.crs is not None


def test_train_model(trained):
    weights = torch.load(io.BytesIO(trained), weights_only=True)
    assert weights["head.weight"].shape == (1, 256, 1, 1)
    build_model(weights=io.BytesIO(trained))  # loads strictly into the model
    # one train and one validation loss per epoch, for fAIr's loss chart
    assert [(len(train), len(val)) for train, val in LOSS_HISTORY] == [(TRAIN_PARAMS["epochs"], TRAIN_PARAMS["epochs"])]


def test_evaluate_model(trained, toy_chips, toy_labels, split, base_weights, monkeypatch):
    baseline = []
    monkeypatch.setattr(pipeline, "log_baseline_metrics", baseline.append)
    monkeypatch.setattr(pipeline, "log_evaluation_results", lambda metrics: None)
    metrics = pipeline.evaluate_model.entrypoint(
        trained, {"image": str(toy_chips)}, str(toy_labels), {}, split, base_weights, class_names=["seagrass"]
    )
    assert set(metrics) == METRICS
    assert all(0 <= value <= 1 for value in metrics.values())
    assert set(baseline[0]) == METRICS


def test_tune_postprocess(trained, toy_chips, toy_labels, split, monkeypatch):
    logged = []
    monkeypatch.setattr(pipeline, "log_metadata", lambda metadata: logged.append(metadata))
    params = pipeline.tune_postprocess.entrypoint(trained, {"image": str(toy_chips)}, str(toy_labels), {}, split)
    # promotion writes each key as `inference.<key>`, so only keys the item's mlm:hyperparameters declares
    assert set(params) == {"confidence_threshold"}
    tune = logged[0]["fair/tune_postprocess"]
    assert params["confidence_threshold"] in {tune["default"], tune["fitted_on_train"]}
    assert tune["fitted_on_train"] in pipeline.THRESHOLD_SWEEP
    # the fitted threshold is kept only when it beats the default on val
    if params["confidence_threshold"] != tune["default"]:
        assert tune["val_mean_iou_fitted"] > tune["val_mean_iou_default"]


def test_evaluate_model_scores_at_the_tuned_threshold(trained, toy_chips, toy_labels, split, base_weights, monkeypatch):
    thresholds = []

    def recording(*args, **kwargs):
        thresholds.append(kwargs["thresholds"])
        return score_model(*args, **kwargs)

    monkeypatch.setattr("ss_hot.evaluate.score_model", recording)
    monkeypatch.setattr(pipeline, "log_baseline_metrics", lambda metrics: None)
    monkeypatch.setattr(pipeline, "log_evaluation_results", lambda metrics: None)
    tuned = {"confidence_threshold": 0.35}
    pipeline.evaluate_model.entrypoint(
        trained, {"image": str(toy_chips)}, str(toy_labels), {}, split, base_weights, recommended_inference_params=tuned
    )
    assert thresholds == [(0.35,), (0.1,)]  # the fine-tuned model at the tuned threshold, the base at its default


def test_export_onnx(trained):
    options = onnxruntime.SessionOptions()  # ty: ignore[possibly-missing-attribute]
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(pipeline.export_onnx.entrypoint(trained), sess_options=options)
    assert [i.name for i in session.get_inputs()] == [INPUT_NAME]
    assert [o.name for o in session.get_outputs()] == [OUTPUT_NAME]
    for batch in (1, 3):
        probability = np.asarray(
            session.run(None, {INPUT_NAME: np.random.rand(batch, 3, 256, 256).astype(np.float32)})[0]
        )
        assert probability.shape == (batch, 256, 256)
        assert np.all((probability >= 0) & (probability <= 1))


class DarkIsSeagrass:
    """A stand-in ONNX session: dark pixels get a high seagrass probability."""

    def get_inputs(self):
        return [SimpleNamespace(name=INPUT_NAME)]

    def run(self, _, inputs):
        return [1.0 - inputs[INPUT_NAME].mean(axis=1)]


def test_run_inference(toy_chips):
    # a fixed threshold: the toy chips' bright half sits near 0.2, above the 0.1 default
    result = pipeline.predict(DarkIsSeagrass(), {"image": str(toy_chips)}, {"confidence_threshold": 0.5})
    assert result["type"] == "FeatureCollection"
    assert len(result["features"]) == 4  # one meadow per chip
    for feature in result["features"]:
        assert feature["geometry"]["type"] == "Polygon"
        assert set(feature["properties"]) == {"class", "confidence", "area_m2"}
        assert feature["properties"]["class"] == 1
        assert 0.5 < feature["properties"]["confidence"] <= 1
        # half of a zoom-23 tile in Timor-Leste is about 4.7 m x 2.4 m
        assert feature["properties"]["area_m2"] == pytest.approx(11.2, rel=0.05)
        lon, lat = feature["geometry"]["coordinates"][0][0]
        assert 125 < lon < 126 and -9 < lat < -8
    assert (
        pipeline.predict(DarkIsSeagrass(), {"image": str(toy_chips)}, {"confidence_threshold": 1.0})["features"] == []
    )


def test_too_coarse_zoom_predicts_nothing(tmp_path, toy_chips):
    # a zoom-18 request, like CI's smoke test: no polygons and no error
    chips = tmp_path / "chips"
    chips.mkdir()
    (chips / "OAM-222600-137308-18.tif").write_bytes(sorted(Path(toy_chips).glob("*.tif"))[0].read_bytes())
    result = pipeline.predict(DarkIsSeagrass(), {"image": str(chips)}, {"confidence_threshold": 0.5})
    assert result == {"type": "FeatureCollection", "features": []}


def test_coarser_zoom_is_upscaled():
    assert chip_scale("OAM-7123196-4393840-23.tif", 256, MODEL_GSD_M) == 1.0
    assert chip_scale("OAM-3561598-2196920-22.tif", 256, MODEL_GSD_M) == 2.0  # x 2.006, rounded: 4 windows, not 9
    with pytest.raises(ValueError, match="too coarse"):
        chip_scale("OAM-890399-549230-20.tif", 256, MODEL_GSD_M)


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts):
    assert block_tile_counts(pipeline, "image") == [256, 96, 96, 36]
