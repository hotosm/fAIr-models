"""Step tests for dinov3-vits16-natural-water.

Each test runs the real @step entrypoint on toy z19 chips and GeoJSON labels. The base checkpoint is the network with
random weights, built here, so nothing is downloaded. Telemetry sinks (zenml/mlflow) are no-ops via models/conftest.py
and no_telemetry() below.
"""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

PIPELINE = "models.dinov3_vits16_natural_water.pipeline"
METRICS = {
    "water_iou",
    "water_precision",
    "water_recall",
    "water_f1",
    "boundary_iou",
    "polygon_precision",
    "polygon_recall",
    "polygon_f1",
}
QUICK = {"epochs": 1, "batch_size": 2, "learning_rate": 1e-3, "early_stop_patience": 0}


@contextmanager
def no_telemetry() -> Iterator[None]:
    """models/conftest.py's mocks, for the session fixtures, which are set up before it runs."""
    with (
        patch(f"{PIPELINE}.log_metadata"),
        patch(f"{PIPELINE}.log_evaluation_results"),
        patch(f"{PIPELINE}.log_loss_history"),
        patch(f"{PIPELINE}.mlflow_training_context", lambda *_a, **_k: nullcontext()),
        patch("fair.zenml.metrics.log_metadata"),
        patch("mlflow.log_metric"),
    ):
        yield


@pytest.fixture(scope="session")
def pretrained_weights(tmp_path_factory: pytest.TempPathFactory) -> str:
    import torch

    from models.dinov3_vits16_natural_water import net

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("weights") / "checkpoint.pt"
    net.save(net.WaterSegmenter(net.new_encoder(None)), path)
    return str(path)


@pytest.fixture(scope="session")
def split_info(toy_chips: Path, toy_labels: Path) -> dict[str, Any]:
    from models.dinov3_vits16_natural_water.pipeline import split_dataset

    with no_telemetry():
        return split_dataset.entrypoint(
            dataset_chips={"image": str(toy_chips)}, dataset_labels=str(toy_labels), hyperparameters={}
        )


@pytest.fixture(scope="session")
def trained(toy_chips: Path, toy_labels: Path, pretrained_weights: str, split_info: dict[str, Any]) -> bytes:
    from models.dinov3_vits16_natural_water.pipeline import train_model

    with no_telemetry():
        return train_model.entrypoint(
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            base_model_weights=pretrained_weights,
            hyperparameters=QUICK,
            split_info=split_info,
            num_classes=2,
        )


def test_split_dataset(split_info: dict[str, Any], tmp_path: Path, toy_chips: Path, toy_labels: Path) -> None:
    """Whole 4 x 4 blocks of OAM tiles go to val; chips without OAM names are split at random."""
    import shutil

    from models.dinov3_vits16_natural_water.pipeline import split_dataset

    assert split_info["strategy"] == "spatial"
    assert split_info["train_count"] > 0 and split_info["val_count"] > 0
    assert set(split_info["train_chip_names"]).isdisjoint(split_info["val_chip_names"])
    assert sorted(split_info["train_chip_names"] + split_info["val_chip_names"]) == sorted(
        p.name for p in toy_chips.iterdir()
    )
    blocks = {
        name: (int(name.split("-")[1]) // 4, int(name.split("-")[2]) // 4)
        for name in split_info["train_chip_names"] + split_info["val_chip_names"]
    }
    train_blocks = {blocks[n] for n in split_info["train_chip_names"]}
    assert train_blocks.isdisjoint(blocks[n] for n in split_info["val_chip_names"])

    for i, chip in enumerate(sorted(toy_chips.iterdir())):
        shutil.copy(chip, tmp_path / f"chip_{i}.tif")
    with no_telemetry():
        info = split_dataset.entrypoint(
            dataset_chips={"image": str(tmp_path)}, dataset_labels=str(toy_labels), hyperparameters={"val_ratio": 0.5}
        )
    assert info["strategy"] == "random" and info["val_count"] == 3


def test_train_model(trained: bytes, pretrained_weights: str) -> None:
    """The step returns a full checkpoint in which only the decoder and the last 4 ViT blocks may have changed."""
    import torch

    from models.dinov3_vits16_natural_water import net

    assert isinstance(trained, bytes)
    model = net.from_bytes(trained)
    base = net.load(pretrained_weights)
    allowed = base.trainable_names()
    base_state = base.state_dict()
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, base_state[k])}
    assert changed <= allowed
    assert not any(k.startswith(f"encoder.blocks.{i}.") for k in changed for i in range(8))


def test_batch_norm_stays_in_eval_mode_while_training(pretrained_weights: str) -> None:
    """Fine-tuning keeps the base model's batch norm statistics; the rest of the decoder trains."""
    import torch

    from models.dinov3_vits16_natural_water import net

    model = net.load(pretrained_weights).train()
    norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert norms and not any(m.training for m in norms)
    assert model.decoder.training and not model.encoder.training


def test_train_model_rejects_a_class_count_other_than_two(
    toy_chips: Path, toy_labels: Path, pretrained_weights: str, split_info: dict[str, Any]
) -> None:
    from models.dinov3_vits16_natural_water.pipeline import train_model

    with no_telemetry(), pytest.raises(ValueError, match="got 3"):
        train_model.entrypoint(
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            base_model_weights=pretrained_weights,
            hyperparameters=QUICK,
            split_info=split_info,
            num_classes=3,
        )


def test_fit_keeps_the_base_weights_when_no_epoch_beats_them(
    toy_chips: Path,
    toy_labels: Path,
    pretrained_weights: str,
    split_info: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from models.dinov3_vits16_natural_water import data, net, train

    scores = iter([(1.0, 0.9), (1.0, 0.1), (1.0, 0.2)])  # base, then two worse epochs
    monkeypatch.setattr(train, "val_iou", lambda *_a, **_k: next(scores))
    labels = data.Labels(data.read_labels(data.labels_file(toy_labels)))
    model = net.load(pretrained_weights)
    base_state = {k: v.clone() for k, v in model.state_dict().items()}
    result = train.fit(
        model,
        train.samples(toy_chips, split_info["train_chip_names"], labels),
        train.samples(toy_chips, split_info["val_chip_names"], labels),
        epochs=2,
        batch_size=2,
        learning_rate=1e-2,
        patience=0,
    )
    assert not result.improved and result.best_epoch == 0
    assert all(torch.equal(v.cpu(), base_state[k]) for k, v in model.state_dict().items())


def test_evaluate_model(
    trained: bytes,
    toy_chips: Path,
    toy_labels: Path,
    split_info: dict[str, Any],
    pretrained_weights: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from models.dinov3_vits16_natural_water import pipeline

    baseline: list[dict[str, float]] = []
    monkeypatch.setattr(pipeline, "log_baseline_metrics", baseline.append)
    with no_telemetry():
        metrics = pipeline.evaluate_model.entrypoint(
            trained_model=trained,
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            hyperparameters={"batch_size": 2},
            split_info=split_info,
            base_model_weights=pretrained_weights,
            num_classes=2,
        )
    assert set(metrics) == METRICS
    assert all(0.0 <= v <= 1.0 for v in metrics.values())
    assert len(baseline) == 1 and set(baseline[0]) == METRICS


def test_tune_threshold_recommends_only_a_better_threshold(
    trained: bytes, toy_chips: Path, toy_labels: Path, split_info: dict[str, Any]
) -> None:
    from models.dinov3_vits16_natural_water.pipeline import tune_threshold
    from models.dinov3_vits16_natural_water.targets import THRESHOLD_GRID

    with no_telemetry():
        params = tune_threshold.entrypoint(
            trained_model=trained,
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            hyperparameters={"batch_size": 2},
            split_info=split_info,
        )
    assert params == {} or (
        set(params) == {"confidence_threshold"} and params["confidence_threshold"] in THRESHOLD_GRID
    )


@pytest.mark.parametrize(("val_prob", "expected"), [(0.52, {"confidence_threshold": 0.55}), (0.48, {})])
def test_tune_threshold_fits_on_train_and_confirms_on_val(
    val_prob: float,
    expected: dict[str, float],
    trained: bytes,
    toy_chips: Path,
    toy_labels: Path,
    split_info: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Train land at 0.52 makes 0.55 the best threshold. It is recommended only when val also has land above the
    default 0.50 and below 0.55 (0.52), not when both thresholds score the same on val (0.48)."""
    from models.dinov3_vits16_natural_water import train
    from models.dinov3_vits16_natural_water.pipeline import tune_threshold

    def fake_probs(_model: Any, items: list[Any], _batch_size: int = 8) -> tuple[Any, Any, Any, float]:
        names = {s.name for s in items}
        land = 0.52 if names == set(split_info["train_chip_names"]) else val_prob
        gt = np.zeros((1, 4, 4), bool)
        gt[:, :2] = True
        return np.where(gt, 0.9, land).astype(np.float32), gt, np.ones_like(gt), 0.0

    monkeypatch.setattr(train, "predict_probs", fake_probs)
    with no_telemetry():
        params = tune_threshold.entrypoint(
            trained_model=trained,
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            hyperparameters={},
            split_info=split_info,
        )
    assert params == expected


def test_export_onnx(trained: bytes) -> None:
    import onnx
    import onnxruntime as ort
    import torch

    from models.dinov3_vits16_natural_water import net
    from models.dinov3_vits16_natural_water.pipeline import export_onnx

    onnx_bytes = export_onnx.entrypoint(trained_model=trained, hyperparameters={}, num_classes=2)
    assert isinstance(onnx_bytes, bytes)
    graph = onnx.load_from_string(onnx_bytes).graph
    assert [i.name for i in graph.input] == ["image"]
    assert [o.name for o in graph.output] == ["water_prob"]

    x = np.random.default_rng(0).standard_normal((2, 3, 256, 256), dtype=np.float32)
    got = np.asarray(ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"]).run(None, {"image": x})[0])
    with torch.no_grad():
        want = net.from_bytes(trained).probabilities(torch.from_numpy(x)).numpy()
    assert got.shape == (2, 1, 256, 256)
    assert np.abs(got - want).max() < 1e-3


def test_augmentation_is_the_r5_base_geometric_pipeline_only() -> None:
    """Only flips, 90 degree rotations, scale crop and zoom out; a uniform colour stays that colour (no photometric
    change), and the mask stays binary and aligned with the image."""
    from models.dinov3_vits16_natural_water import augment

    assert augment.STEPS == ("hflip", "vflip", "rot90", "scale_crop", "zoom_out")
    rng = np.random.default_rng(0)
    img = np.zeros((256, 256, 3), np.float32)
    img[..., 2] = 0.6
    mask = np.zeros((256, 256), bool)
    mask[64:192, 32:160] = True
    img[mask] = (0.1, 0.2, 0.3)
    seen: set[str] = set()
    for _ in range(200):
        out_img, out_mask, out_valid, steps = augment.base_geometric(img, mask, np.ones_like(mask), rng)
        seen |= set(steps)
        assert set(steps) <= set(augment.STEPS)
        assert not {"scale_crop", "zoom_out"} <= set(steps)
        assert out_img.shape == img.shape and out_mask.dtype == bool and out_valid.all()
        colours = {tuple(round(float(v), 3) for v in c) for c in out_img.reshape(-1, 3)[::97]}
        assert colours <= {(0.0, 0.0, 0.6), (0.1, 0.2, 0.3)} or "scale_crop" in steps or "zoom_out" in steps
    assert seen == set(augment.STEPS)


class _AllWaterSession:
    """A stand-in onnxruntime session that calls every pixel water."""

    class _Input:
        name = "image"

    def get_inputs(self) -> list[Any]:
        return [self._Input()]

    def run(self, _outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        x = feeds["image"]
        return [np.ones((x.shape[0], 1, x.shape[2], x.shape[3]), np.float32)]


def test_predict(generate_toy_dataset: dict[str, Any], toy_chips: Path) -> None:
    """Water across neighbouring chips comes out as one polygon in lon/lat covering the chips."""
    import shapely

    from models.dinov3_vits16_natural_water.predict import predict

    result = predict(_AllWaterSession(), {"image": str(toy_chips)}, {"confidence_threshold": 0.5})
    assert result["type"] == "FeatureCollection"
    assert len(result["features"]) == 1
    feature = result["features"][0]
    assert feature["properties"]["class"] == 1 and feature["properties"]["confidence"] == 1.0
    west, south, east, north = generate_toy_dataset["bbox"]
    polygon = shapely.geometry.shape(feature["geometry"])
    assert polygon.is_valid
    assert polygon.area == pytest.approx(shapely.box(west, south, east, north).area, rel=1e-3)


def test_predict_rejects_a_chip_of_another_size(toy_chips: Path, tmp_path: Path) -> None:
    import rasterio

    from models.dinov3_vits16_natural_water.predict import predict

    with rasterio.open(next(toy_chips.glob("OAM-*.tif"))) as src:
        pixels, profile = src.read()[:, :128, :128], src.profile
    profile.update(width=128, height=128)
    with rasterio.open(tmp_path / "OAM-1-1-19.tif", "w", **profile) as dst:
        dst.write(pixels)
    with pytest.raises(ValueError, match="expected 256 x 256 px"):
        predict(_AllWaterSession(), {"image": str(tmp_path)}, {})


def test_polygon_counts_match_regions_and_drop_small_predictions() -> None:
    """One water body found, one missed, one false polygon, and a 4 px prediction that min_area_px drops."""
    from models.dinov3_vits16_natural_water.targets import polygon_counts

    gt, pred = np.zeros((1, 64, 64), bool), np.zeros((1, 64, 64), bool)
    gt[0, :20, :20] = pred[0, :20, 2:20] = True
    gt[0, 40:60, :20] = True
    pred[0, 40:60, 40:60] = True
    pred[0, 30:32, 30:32] = True
    valid = np.ones_like(gt)
    assert polygon_counts(pred, gt, valid, min_area_px=32) == (1, 1, 1)
    assert polygon_counts(pred, gt, valid, min_area_px=0) == (1, 2, 1)
    assert polygon_counts(np.zeros_like(gt), np.zeros_like(gt), valid, min_area_px=32) == (0, 0, 0)


def test_preprocess_and_postprocess(toy_chips: Path) -> None:
    from models.dinov3_vits16_natural_water.pipeline import postprocess, preprocess

    x = preprocess(next(toy_chips.glob("OAM-*.tif")))
    assert x.shape == (1, 3, 256, 256) and x.dtype == np.float32
    probs = np.zeros((1, 1, 4, 4), np.float32)
    probs[0, 0, :2] = 0.9
    mask = postprocess(probs, {"confidence_threshold": 0.35})
    assert mask.dtype == np.uint8 and mask.sum() == 8
