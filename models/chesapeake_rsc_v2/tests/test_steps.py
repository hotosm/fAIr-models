"""Check the fAIr step contracts, dynamic ONNX export, and road geometry."""

import io
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import onnxruntime
import pytest
import rasterio
import segmentation_models_pytorch as smp
import torch
from rasterio.crs import CRS
from rasterio.transform import from_origin
from scipy import ndimage as ndi

from models.chesapeake_rsc_v2 import inference, pipeline
from models.chesapeake_rsc_v2.centerlines import probability_ridges, trace


def test_example_dataset_is_compatible(generate_toy_dataset):
    import pystac

    from fair.stac.validators import validate_compatibility

    model = pystac.Item.from_file(str(Path(pipeline.__file__).with_name("stac-item.json")))
    dataset = pystac.Item.from_file(str(generate_toy_dataset["dataset_stac_item"]))
    assert validate_compatibility(model, dataset) == []


@pytest.fixture(scope="module")
def split(toy_chips, toy_labels):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "log_metadata", lambda **kwargs: None)
        return pipeline.split_dataset.entrypoint({"image": str(toy_chips)}, str(toy_labels), {})


@pytest.fixture(scope="module")
def base_weights(tmp_path_factory):
    weights = os.environ.get("CHESAPEAKE_RGB_CHECKPOINT")
    if not weights:
        path = tmp_path_factory.mktemp("weights") / "checkpoint.pt"
        model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=2)
        torch.save(model.state_dict(), path)
        weights = str(path)
    return weights


@pytest.fixture(scope="module")
def trained(toy_chips, toy_labels, split, base_weights):
    import contextlib

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "mlflow_training_context", lambda *args: contextlib.nullcontext())
        import mlflow

        patch.setattr(mlflow, "log_metric", lambda *args, **kwargs: None)
        patch.setattr(pipeline, "log_loss_history", lambda *args: None)
        return pipeline.train_model.entrypoint(
            {"image": str(toy_chips)},
            str(toy_labels),
            base_weights,
            {"epochs": 1, "batch_size": 2},
            split,
        )


def test_train_model_logs_train_and_val_loss_per_epoch(toy_chips, toy_labels, split, base_weights, monkeypatch):
    import contextlib

    import mlflow

    history = []
    monkeypatch.setattr(pipeline, "mlflow_training_context", lambda *args: contextlib.nullcontext())
    monkeypatch.setattr(mlflow, "log_metric", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "log_loss_history", lambda train, val: history.append((train, val)))
    pipeline.train_model.entrypoint(
        {"image": str(toy_chips)}, str(toy_labels), base_weights, {"epochs": 2, "batch_size": 2}, split
    )
    [(train_losses, val_losses)] = history
    assert len(train_losses) == len(val_losses) == 2
    assert all(loss > 0 for loss in train_losses + val_losses)


def test_validation_loss_without_valid_pixels_fails():
    from models.chesapeake_rsc_v2.training import IGNORE

    model = smp.Unet("resnet18", encoder_weights=None, in_channels=3, classes=2)
    loader = [(torch.zeros(1, 3, 64, 64), torch.full((1, 64, 64), IGNORE))]

    with pytest.raises(ValueError, match="No valid validation pixels"):
        pipeline._validate(model, loader, "cpu")


def test_split_dataset(split):
    names = split["train_chip_names"] + split["val_chip_names"] + split["test_chip_names"]
    assert min(split["train_count"], split["val_count"], split["test_count"]) >= 4
    assert len(set(names)) == len(names)


def test_train_model(trained, base_weights):
    weights = torch.load(io.BytesIO(trained), weights_only=True)
    base = torch.load(base_weights, weights_only=True)
    # On the toy chips no epoch may beat the base val F1, so the kept weights can be the base model's.
    assert weights.keys() == base.keys()
    assert weights["encoder.conv1.weight"].shape[1] == 3


@pytest.mark.parametrize(("scores", "kept"), [([0.1, 0.3, 0.5, 0.4], 2), ([0.6, 0.3, 0.5, 0.4], 0)])
def test_train_model_keeps_the_highest_val_road_f1_base_included(
    toy_chips, toy_labels, split, base_weights, monkeypatch, scores, kept
):
    import contextlib

    import mlflow

    snapshots = []
    script = iter(scores)

    def scripted_validation(model, loader, device):
        snapshots.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        # The loss falls while F1 peaks earlier, so only F1 can pick the kept weights.
        return 1.0 - len(snapshots) / 10, next(script)

    monkeypatch.setattr(pipeline, "mlflow_training_context", lambda *args: contextlib.nullcontext())
    monkeypatch.setattr(mlflow, "log_metric", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "log_loss_history", lambda *args: None)
    monkeypatch.setattr(pipeline, "_validate", scripted_validation)
    trained = pipeline.train_model.entrypoint(
        {"image": str(toy_chips)}, str(toy_labels), base_weights, {"epochs": 3, "batch_size": 2}, split
    )
    weights = torch.load(io.BytesIO(trained), weights_only=True)
    assert all(torch.equal(weights[k], v) for k, v in snapshots[kept].items())
    assert not all(torch.equal(weights[k], v) for k, v in snapshots[3].items())


def test_evaluate_model(trained, toy_chips, toy_labels, split, tmp_path, monkeypatch):
    from models.chesapeake_rsc_v2 import training

    base = tmp_path / "base.pt"
    torch.save(smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=2).state_dict(), base)
    baseline = []
    loaded = []
    intervals = []
    monkeypatch.setattr(pipeline, "log_baseline_metrics", baseline.append)
    monkeypatch.setattr(pipeline, "log_metric_intervals", intervals.append)
    block_intervals = Mock(wraps=pipeline.block_intervals)
    monkeypatch.setattr(pipeline, "block_intervals", block_intervals)
    load_model = training.load_model
    monkeypatch.setattr(training, "load_model", lambda source: loaded.append(source) or load_model(source))
    metrics = pipeline.evaluate_model.entrypoint(
        trained, {"image": str(toy_chips)}, str(toy_labels), {}, split, str(base)
    )
    assert set(metrics) == {"road_f1", "road_iou"}
    assert all(0 <= value <= 1 for value in metrics.values())
    assert loaded[0].getvalue() == trained
    assert Path(loaded[1]) == base
    assert set(baseline[0]) == set(metrics)
    # The toy test split is one group of touching blocks, which gives no interval.
    assert (intervals[0]["groups"], intervals[0]["metrics"]) == (1, {})
    assert intervals[0]["block_size"] == split["block_size"]
    counts, scores, _ = block_intervals.call_args.args
    base = block_intervals.call_args.kwargs["baseline_counts"]
    assert set(counts) == set(base) == set(split["test_chip_names"])
    assert (scores(pipeline.sum_counts(counts)), scores(pipeline.sum_counts(base))) == (metrics, baseline[0])


def test_evaluate_model_scores_roads_at_the_inference_threshold(trained, toy_chips, toy_labels, split, monkeypatch):
    from models.chesapeake_rsc_v2 import training

    class Unsure(torch.nn.Module):
        """Road probability 0.2 everywhere: below 0.5, above the 0.08 that inference traces from."""

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            shape = (images.shape[0], 1, *images.shape[2:])
            return torch.cat([torch.zeros(shape), torch.full(shape, math.log(0.2 / 0.8))], dim=1)

    monkeypatch.setattr(pipeline, "log_baseline_metrics", lambda metrics: None)
    monkeypatch.setattr(pipeline, "log_metric_intervals", lambda intervals: None)
    monkeypatch.setattr(training, "load_model", lambda source: Unsure())
    metrics = pipeline.evaluate_model.entrypoint(trained, {"image": str(toy_chips)}, str(toy_labels), {}, split, "base")
    assert metrics["road_f1"] > 0


def test_road_metrics_pool_pixel_counts_across_chips():
    chips = {"a": {"tp": 3, "predicted": 4, "actual": 6}, "b": {"tp": 0, "predicted": 0, "actual": 2}}

    assert pipeline.road_metrics(pipeline.sum_counts(chips)) == {"road_f1": 0.5, "road_iou": 3 / 9}


def test_export_onnx(trained):
    options = onnxruntime.SessionOptions()  # ty: ignore[possibly-missing-attribute]
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(pipeline.export_onnx.entrypoint(trained), sess_options=options)
    for height, width in ((64, 96), (256, 256)):
        logits = session.run(None, {"image": np.zeros((1, 3, height, width), np.float32)})[0]
        assert isinstance(logits, np.ndarray)
        assert logits.shape == (1, 2, height, width)
        assert np.isfinite(logits).all()


def test_run_inference(toy_chips, tmp_path):
    for chip in sorted(toy_chips.glob("*.tif"))[:2]:
        (tmp_path / chip.name).symlink_to(chip)

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="image")]

        def run(self, _, inputs):
            road = 10 * (inputs["image"][:, 0] - 0.5)
            return [np.stack((-road, road), axis=1)]

    result = pipeline.predict(Session(), {"image": str(tmp_path)}, {})
    assert len(result["features"]) == 1
    feature = result["features"][0]
    assert set(feature["properties"]) == {"class", "confidence"}
    assert feature["properties"]["class"] == 1
    assert 0 <= feature["properties"]["confidence"] <= 1
    assert feature["geometry"]["type"] == "LineString"
    rgb, valid, _, _ = inference._mosaic(sorted(tmp_path.glob("*.tif")))
    probability = inference._blend_probabilities(Session(), rgb, valid)
    _, smoothed = probability_ridges(probability, valid, 0.08)
    assert feature["properties"]["confidence"] <= smoothed.max()
    with rasterio.open(sorted(tmp_path.glob("*.tif"))[0]) as src:
        seam = src.bounds.right
    x = [lon for lon, _ in feature["geometry"]["coordinates"]]
    assert min(x) < seam < max(x)
    params = {"confidence_threshold": 1}
    assert pipeline.predict(Session(), {"image": str(tmp_path)}, params)["features"] == []
    assert len(pipeline.predict(Session(), {"image": str(tmp_path)}, {"min_road_length_m": 50})["features"]) == 1
    assert pipeline.predict(Session(), {"image": str(tmp_path)}, {"min_road_length_m": 70})["features"] == []
    for bad in (-1, float("nan")):
        with pytest.raises(ValueError, match="min_road_length_m"):
            pipeline.predict(Session(), {"image": str(tmp_path)}, {"min_road_length_m": bad})


def test_centerline_junction():
    mask = np.zeros((32, 32), dtype=bool)
    mask[16, 2:30] = True
    mask[4:17, 16] = True
    mask[17:19, 16] = True
    probability = np.full(mask.shape, 0.75, dtype=np.float32)
    features = trace(mask, from_origin(85, 27, 0.00001, 0.00001), CRS.from_epsg(4326), probability)
    assert len(features) == 3
    assert all(f["properties"]["confidence"] == pytest.approx(0.75) for f in features)
    ends = [
        tuple(point) for f in features for point in (f["geometry"]["coordinates"][0], f["geometry"]["coordinates"][-1])
    ]
    assert max(ends.count(point) for point in ends) == 3


def test_trace_drops_short_networks():
    mask = np.zeros((32, 32), dtype=bool)
    mask[4, 2:30] = True
    mask[20, 2:7] = True
    mask[28, 10:20] = True
    mask[25:28, 15] = True
    probability = np.full(mask.shape, 0.5, dtype=np.float32)
    grid = from_origin(85, 27, 0.00001, 0.00001)
    features = trace(mask, grid, CRS.from_epsg(4326), probability, min_length=10)
    lats = {round(lat, 7) for f in features for _, lat in f["geometry"]["coordinates"]}
    assert round(27 - 0.00001 * 20.5, 7) not in lats
    assert round(27 - 0.00001 * 4.5, 7) in lats
    assert round(27 - 0.00001 * 28.5, 7) in lats
    assert len(trace(mask, grid, CRS.from_epsg(4326), probability)) == len(features) + 1


def test_mosaic_resamples_at_training_gsd(tmp_path):
    path = tmp_path / "coarse.tif"
    transform = from_origin(500_000, 3_100_000, 1.2, 1.2)
    with rasterio.open(
        path, "w", driver="GTiff", width=4, height=4, count=3, dtype="uint8", crs="EPSG:32645", transform=transform
    ) as dst:
        dst.write(np.full((3, 4, 4), 80, dtype=np.uint8))
    rgb, valid, grid, _ = inference._mosaic([path])
    assert rgb.shape == (3, 8, 8)
    assert np.all(rgb == 80) and valid.all()
    assert grid.a == pytest.approx(0.6)
    assert grid.e == pytest.approx(-0.6)


def test_hann_blends_probabilities_before_threshold(monkeypatch):
    monkeypatch.setattr(inference, "PATCH_SIZE", 8)
    monkeypatch.setattr(inference, "STRIDE", 4)

    class Session:
        calls = 0

        def get_inputs(self):
            return [SimpleNamespace(name="image")]

        def run(self, _, inputs):
            self.calls += 1
            probability = 0.1 if self.calls == 1 else 0.7
            shape = inputs["image"].shape[-2:]
            road_logit = np.full(shape, np.log(probability / (1 - probability)), dtype=np.float32)
            return [np.stack((np.zeros_like(road_logit), road_logit))[None]]

    session = Session()
    valid = np.ones((8, 12), dtype=bool)
    valid[0, 0] = False
    scores = inference._blend_probabilities(session, np.zeros((3, 8, 12), dtype=np.uint8), valid)
    assert session.calls == 2
    assert scores[0, 0] == 0
    np.testing.assert_allclose(scores[1:, :4], 0.1, atol=1e-6)
    np.testing.assert_allclose(scores[:, 8:], 0.7, atol=1e-6)
    weights = np.maximum(np.outer(np.hanning(8), np.hanning(8)), 1e-3)
    expected = (0.1 * weights[3, 5] + 0.7 * weights[3, 1]) / (weights[3, 5] + weights[3, 1])
    assert scores[3, 5] == pytest.approx(expected)


def test_ridge_spans_processing_stripes():
    cols = np.arange(32, dtype=np.float32)
    profile = 0.18 * np.exp(-0.5 * ((cols - 16) / 2) ** 2)
    probability = np.broadcast_to(profile, (540, 32))
    valid = np.ones(probability.shape, dtype=bool)
    ridges, _ = probability_ridges(probability, valid, 0.08)
    noise = np.random.default_rng(0).random((700, 300), dtype=np.float32)
    _, noise_smoothed = probability_ridges(noise, np.ones(noise.shape, dtype=bool), 0.08)
    np.testing.assert_allclose(noise_smoothed, ndi.gaussian_filter(noise, 1.4, radius=6), atol=1e-6)
    assert not (probability >= 0.25).any()
    assert ridges[1:-1, 16].all()
    assert ridges.sum() == 538


def test_centerlines_reproject_to_wgs84():
    mask = np.zeros((8, 8), dtype=bool)
    mask[4, 1:7] = True
    grid = from_origin(111319.49079327357, 111325.1428663851, 1, 1)
    probability = np.zeros(mask.shape, dtype=np.float32)
    probability[4, 1:7] = np.linspace(0.2, 0.8, 6)
    features = trace(mask, grid, CRS.from_epsg(3857), probability)
    assert features[0]["properties"]["confidence"] == pytest.approx(0.5)
    coords = features[0]["geometry"]["coordinates"]
    assert all(1 < lon < 1.001 and 0.999 < lat < 1 for lon, lat in coords)


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts) -> None:
    from models.chesapeake_rsc_v2 import pipeline

    assert block_tile_counts(pipeline, "image") == [144, 120, 120, 100]
