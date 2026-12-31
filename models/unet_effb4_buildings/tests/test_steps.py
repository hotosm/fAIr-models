"""Step tests for unet-effb4-buildings.

The claim this model makes is that two buildings sharing a wall come out as two
objects. A semantic mask cannot express that: the pair is one connected component
whatever threshold is chosen. So the tests below fix the mask and vary only the
seeding channel, which is what decides the object count.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import onnx
import pytest
import rasterio
import scipy.ndimage
import torch
from rasterio.transform import from_origin
from shapely.geometry import shape

from models.unet_effb4_buildings import pipeline
from models.unet_effb4_buildings.decode import IMAGENET_MEAN, IMAGENET_STD, d4_mean, d4_views
from models.unet_effb4_buildings.pipeline import export_onnx, split_dataset, train_model
from models.unet_effb4_buildings.predict import postprocess, predict, preprocess
from models.unet_effb4_buildings.train import (
    build_loader,
    build_model,
    dist4_loss,
    dist4_targets,
    instance_scores,
    normalise_batch,
)

MODEL_DIR = Path(__file__).resolve().parents[1]


class Chip:
    """A 4-channel logit volume built to order: mask, EDT, boundary, centreness."""

    SIZE = 64
    HIGH, LOW = 8.0, -8.0

    def __init__(self) -> None:
        self.logits = np.full((4, self.SIZE, self.SIZE), self.LOW, np.float32)

    def terrace(self) -> Chip:
        """One mask blob spanning two buildings, with a seed in each half."""
        self.logits[0, 20:44, 10:54] = self.HIGH
        self.logits[1, 24:40, 14:30] = self.HIGH
        self.logits[1, 24:40, 34:50] = self.HIGH
        self.logits[2, 20:44, 31:33] = self.HIGH
        self.logits[3, 28:36, 18:26] = self.HIGH
        self.logits[3, 28:36, 38:46] = self.HIGH
        return self

    def single(self) -> Chip:
        self.logits[0, 20:44, 10:30] = self.HIGH
        self.logits[1, 24:40, 14:26] = self.HIGH
        self.logits[3, 28:36, 16:24] = self.HIGH
        return self

    def speck(self) -> Chip:
        """A 4 x 4 px detection, below the default minimum instance size."""
        self.logits[0, 2:6, 2:6] = self.HIGH
        self.logits[3, 3:5, 3:5] = self.HIGH
        return self

    def mask_components(self) -> int:
        return int(scipy.ndimage.label(self.logits[0] > 0)[1])


def instance_count(labels: np.ndarray) -> int:
    return len(np.unique(labels)) - 1  # unique labels minus background


def test_watershed_separates_what_the_mask_merges() -> None:
    chip = Chip().terrace()
    assert chip.mask_components() == 1, "fixture must present a single blob"
    assert instance_count(postprocess(chip.logits)) == 2


def test_single_building_stays_one_instance() -> None:
    assert instance_count(postprocess(Chip().single().logits)) == 1


def test_empty_prediction_yields_no_instances() -> None:
    assert instance_count(postprocess(Chip().logits)) == 0


def test_labels_are_integers_with_zero_background() -> None:
    labels = postprocess(Chip().terrace().logits)
    assert np.issubdtype(labels.dtype, np.integer)
    assert labels.min() == 0
    assert labels.shape == (Chip.SIZE, Chip.SIZE)


def test_threshold_cannot_grow_the_footprint() -> None:
    chip = Chip().terrace()
    loose = (postprocess(chip.logits, {"confidence_threshold": 0.1}) > 0).sum()
    tight = (postprocess(chip.logits, {"confidence_threshold": 0.9}) > 0).sum()
    assert tight <= loose


def test_small_instances_are_dropped() -> None:
    chip = Chip().single().speck()
    assert instance_count(postprocess(chip.logits)) == 1
    assert instance_count(postprocess(chip.logits, {"min_instance_px": 0})) == 2


class FakeSession:
    """Stands in for the ONNX model: building mask where the input is red, centreness peak where it is green."""

    class _Input:
        name = "input"

    def get_inputs(self) -> list:
        return [self._Input()]

    def run(self, _outputs: object, feed: dict) -> list[np.ndarray]:
        x = next(iter(feed.values()))  # (B, 3, H, W), ImageNet-normalised: > 0 means a bright band
        out = np.full((x.shape[0], 4, x.shape[2], x.shape[3]), -8.0, np.float32)
        out[:, 0][x[:, 0] > 0] = 8.0
        out[:, 3][x[:, 1] > 0] = 8.0
        return [out]


RES = 3e-6  # degrees per pixel, about 30 cm


def _write_chip(path: Path, rgb: np.ndarray, west: float, north: float) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=rgb.shape[2],
        height=rgb.shape[1],
        count=3,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(west, north, RES, RES),
    ) as dst:
        dst.write(rgb)


def _building(rgb: np.ndarray, rows: slice, cols: slice, centre: tuple[slice, slice]) -> None:
    rgb[0, rows, cols] = 255
    rgb[1][centre] = 255


def test_predict_keeps_a_building_whole_across_chip_borders(tmp_path: Path) -> None:
    left, right = np.zeros((3, 256, 256), np.uint8), np.zeros((3, 256, 256), np.uint8)
    _building(left, slice(100, 156), slice(200, 256), (slice(126, 130), slice(226, 230)))
    _building(right, slice(100, 156), slice(0, 60), (slice(0, 0), slice(0, 0)))  # no centre in this chip
    _write_chip(tmp_path / "OAM-1-1-19.tif", left, 85.5, 27.6)
    _write_chip(tmp_path / "OAM-2-1-19.tif", right, 85.5 + 256 * RES, 27.6)

    features = predict(FakeSession(), {"image": str(tmp_path)}, {"confidence_threshold": 0.5})["features"]
    assert len(features) == 1
    west, _, east, _ = shape(features[0]["geometry"]).bounds
    assert west == pytest.approx(85.5 + 200 * RES) and east == pytest.approx(85.5 + 316 * RES)


@pytest.mark.parametrize("size", [512, 100])
def test_predict_georeferences_chips_of_any_size(tmp_path: Path, size: int) -> None:
    rgb = np.zeros((3, size, size), np.uint8)
    top, left = size - 70, size - 60
    centre = (slice(top + 18, top + 22), slice(left + 18, left + 22))
    _building(rgb, slice(top, top + 40), slice(left, left + 40), centre)
    _write_chip(tmp_path / "OAM-1-1-19.tif", rgb, 85.5, 27.6)

    features = predict(FakeSession(), {"image": str(tmp_path)}, {"confidence_threshold": 0.5})["features"]
    assert len(features) == 1
    west, south, east, north = shape(features[0]["geometry"]).bounds
    assert (west, east) == (pytest.approx(85.5 + left * RES), pytest.approx(85.5 + (left + 40) * RES))
    assert (north, south) == (pytest.approx(27.6 - top * RES), pytest.approx(27.6 - (top + 40) * RES))


def test_d4_views_round_trip() -> None:
    """Every TTA view must be mapped back onto the original pixel grid."""
    batch = np.random.rand(1, 4, 16, 16).astype(np.float32)
    views = d4_views(batch)
    assert views.shape == (8, 4, 16, 16)
    assert len({v.tobytes() for v in views}) == 8, "views must be distinct"
    np.testing.assert_allclose(d4_mean(views), batch[0], rtol=1e-6)


def test_preprocess_gives_the_model_input() -> None:
    x = preprocess(np.full((3, 256, 256), 255, np.uint8))
    assert x.shape == (1, 3, 256, 256) and x.dtype == np.float32
    np.testing.assert_allclose(x[0, :, 0, 0], (1 - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD), rtol=1e-6)


def test_normalise_batch_normalises_and_binarises() -> None:
    batch = {
        "image": torch.full((2, 3, 64, 64), 255, dtype=torch.uint8),
        "mask": torch.full((2, 1, 64, 64), 3, dtype=torch.long),
    }
    images, masks = normalise_batch(batch)
    assert images.shape == (2, 3, 64, 64)
    assert images.dtype == torch.float32
    assert set(masks.unique().tolist()) <= {0, 1}, "mask must be clamped to binary"
    assert masks.shape == (2, 64, 64)


def test_stac_item_declares_instance_segmentation() -> None:
    item = json.loads((MODEL_DIR / "stac-item.json").read_text())
    assert item["properties"]["mlm:tasks"] == ["instance-segmentation"]


# ---------------------------------------------------------------------------
# Fine-tuning targets and loss
# ---------------------------------------------------------------------------


def _two_buildings_with_an_alley() -> np.ndarray:
    mask = np.zeros((80, 100), np.uint8)
    mask[30:50, 20:40] = 1
    mask[30:50, 43:63] = 1  # 3 px alley at columns 40-42
    return mask


def test_dist4_targets_follow_base_training() -> None:
    mask = _two_buildings_with_an_alley()
    targets, weight = dist4_targets(mask)
    assert targets.shape == (4, 80, 100) and weight.shape == (80, 100)
    np.testing.assert_array_equal(targets[0], mask)

    labels, n = scipy.ndimage.label(mask)
    assert n == 2
    for i in (1, 2):
        inside = labels == i
        assert targets[1][inside].max() == pytest.approx(1.0), "EDT is normalised per building"
        assert ((targets[3] == 1.0) & inside).sum() == 1, "one centreness peak per building"
    assert not targets[1][mask == 0].any() and not targets[3][mask == 0].any()

    # each building dilated by 2 px reaches column 41 from both sides: that column is their shared boundary
    assert targets[2][30:50, 41].all() and targets[2].sum() == 20
    assert weight[40, 41] > 5.0, "alley pixels cost more"
    assert weight[0, 0] == pytest.approx(1.0, abs=1e-3), "open ground keeps weight 1"


def test_finetune_loss_reaches_every_output_channel() -> None:
    """Fine-tuning once supervised only the mask, so the centreness that seeds the watershed drifted unsupervised."""
    model = build_model()
    targets, weight = (torch.from_numpy(a)[None] for a in dist4_targets(_two_buildings_with_an_alley()[:64, :64]))
    dist4_loss(model(torch.randn(1, 3, 64, 64)), targets, weight).backward()
    grad = model.segmentation_head[0].weight.grad  # one row per output channel
    assert all(grad[c].abs().sum() > 0 for c in range(4))


# ---------------------------------------------------------------------------
# Pipeline steps, exercised against the toy dataset from tests/conftest.py.
# ---------------------------------------------------------------------------

TOY_HYPERPARAMETERS: dict = {
    "val_ratio": 0.2,
    "split_seed": 42,
    "samples_per_epoch": 4,
    "batch_size": 2,
    "epochs": 1,
    "chip_size": 64,
    "freeze_encoder": True,
}


def test_split_dataset(generate_toy_dataset: dict[str, Path]) -> None:
    info = split_dataset.entrypoint(
        dataset_chips={"image": str(generate_toy_dataset["chips"])},
        dataset_labels=str(generate_toy_dataset["labels"]),
        hyperparameters=TOY_HYPERPARAMETERS,
    )
    splits = [set(info[f"{key}_chip_names"]) for key in ("train", "val", "test")]
    assert all(splits) and sum(map(len, splits)) == len(set().union(*splits))
    assert set().union(*splits) <= {p.name for p in generate_toy_dataset["chips"].glob("*.tif")}
    assert [info[f"{key}_count"] for key in ("train", "val", "test")] == list(map(len, splits))


def test_build_loader_reads_rgb_from_rgb_and_rgba_chips(generate_toy_dataset: dict[str, Path], tmp_path: Path) -> None:
    chips = sorted(generate_toy_dataset["chips"].glob("*.tif"))
    for i, path in enumerate(chips):
        with rasterio.open(path) as src:
            profile, rgb = src.profile, src.read()
        band = [rgb, np.full_like(rgb[:1], 255)] if i % 2 == 0 else [rgb]
        with rasterio.open(tmp_path / path.name, "w", **{**profile, "count": 3 + (i % 2 == 0)}) as dst:
            dst.write(np.concatenate(band))
    loader = build_loader(
        str(tmp_path),
        [p.name for p in chips],
        str(generate_toy_dataset["labels"]),
        chip_size=64,
        length=4,
        batch_size=4,
    )
    assert next(iter(loader))["image"].shape[1] == 3


def _train_one_epoch(toy: dict[str, Path], epochs: int = 1):
    info = split_dataset.entrypoint(
        dataset_chips={"image": str(toy["chips"])},
        dataset_labels=str(toy["labels"]),
        hyperparameters=TOY_HYPERPARAMETERS,
    )
    model = train_model.entrypoint(
        dataset_chips={"image": str(toy["chips"])},
        dataset_labels=str(toy["labels"]),
        base_model_weights="",
        hyperparameters={**TOY_HYPERPARAMETERS, "epochs": epochs},
        split_info=info,
        num_classes=4,
    )
    return model, info


@pytest.mark.parametrize(("scores", "kept"), [([0.1, 0.5, 0.3], 1), ([0.6, 0.5, 0.3], 0)])
def test_train_model_keeps_the_weights_with_the_highest_val_f1_base_included(
    generate_toy_dataset: dict[str, Path], monkeypatch: pytest.MonkeyPatch, scores: list[float], kept: int
) -> None:
    snapshots = []
    script = iter(scores)

    def scripted_f1(model, device, chips, polygons):
        snapshots.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        return next(script)

    monkeypatch.setattr(pipeline, "_val_instance_f1", scripted_f1)
    model, _ = _train_one_epoch(generate_toy_dataset, epochs=2)
    weights = model.state_dict()
    assert all(torch.equal(weights[k], v) for k, v in snapshots[kept].items())
    assert not all(torch.equal(weights[k], v) for k, v in snapshots[2].items())


def test_train_model_keeps_the_frozen_encoder_batchnorm_statistics(
    generate_toy_dataset: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from models.unet_effb4_buildings import train

    load = train.load_base_model
    loaded = {}

    def recording_load(weights, device):
        model = load(weights, device)
        loaded.update({k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()})
        return model

    monkeypatch.setattr(train, "load_base_model", recording_load)
    model, _ = _train_one_epoch(generate_toy_dataset)
    stats = {k: v for k, v in model.encoder.state_dict().items() if k.endswith(("running_mean", "running_var"))}
    assert stats and all(torch.equal(v, loaded[k]) for k, v in stats.items())


def test_train_model(generate_toy_dataset: dict[str, Path]) -> None:
    model, _ = _train_one_epoch(generate_toy_dataset)
    assert model is not None
    assert hasattr(model, "parameters")
    assert next(model.parameters()).device.type == "cpu"


def test_evaluate_model(generate_toy_dataset: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, info = _train_one_epoch(generate_toy_dataset)
    base_weights = tmp_path / "base.pth"
    torch.save(model.state_dict(), base_weights)
    baselines: list[dict] = []
    intervals: list[dict] = []
    monkeypatch.setattr(pipeline, "log_baseline_metrics", baselines.append)
    monkeypatch.setattr(pipeline, "log_metric_intervals", intervals.append)
    block_intervals = Mock(wraps=pipeline.block_intervals)
    monkeypatch.setattr(pipeline, "block_intervals", block_intervals)

    metrics = pipeline.evaluate_model.entrypoint(
        trained_model=model,
        dataset_chips={"image": str(generate_toy_dataset["chips"])},
        dataset_labels=str(generate_toy_dataset["labels"]),
        hyperparameters=TOY_HYPERPARAMETERS,
        split_info=info,
        base_model_weights=str(base_weights),
        num_classes=4,
    )
    declared = {
        m["key"] for m in json.loads((MODEL_DIR / "stac-item.json").read_text())["properties"]["fair:metrics_spec"]
    }
    assert set(metrics) == declared, "promotion fails when a declared metric is missing"
    assert all(0.0 <= value <= 1.0 for value in metrics.values()), metrics
    # the base weights are the trained ones here, so the baseline must score the same
    assert baselines == [metrics]
    # The toy test split is one group of touching blocks, which gives no interval.
    assert (intervals[0]["groups"], intervals[0]["metrics"]) == (1, {})
    counts, scores, _ = block_intervals.call_args.args
    base = block_intervals.call_args.kwargs["baseline_counts"]
    assert set(counts) == set(base) == set(info["test_chip_names"])
    assert scores(pipeline.sum_counts(counts)) == scores(pipeline.sum_counts(base)) == metrics


def test_instance_scores_match_at_iou_above_half() -> None:
    truth = np.zeros((40, 40), np.int32)
    truth[0:10, 0:10] = 1
    truth[20:30, 20:30] = 2
    pred = np.zeros((40, 40), np.int32)
    pred[0:10, 0:10] = 5  # the first building exactly; ids need not be consecutive
    pred[20:30, 20:24] = 7  # 40 of the second building's 100 px: IoU 0.4, no match

    scores = instance_scores([(pred, truth)])
    assert scores["pixel_iou"] == pytest.approx(140 / 200)
    assert scores["instance_precision"] == scores["instance_recall"] == scores["instance_f1"] == 0.5
    assert scores["panoptic_quality"] == pytest.approx(1.0 / (1 + 0.5 + 0.5))


def test_export_onnx(generate_toy_dataset: dict[str, Path]) -> None:
    """The exported graph must name every dynamic axis, or a serving layer
    cannot tell height from batch."""
    model, _ = _train_one_epoch(generate_toy_dataset)
    blob = export_onnx.entrypoint(
        trained_model=model,
        hyperparameters=TOY_HYPERPARAMETERS,
        num_classes=4,
    )
    assert isinstance(blob, bytes) and len(blob) > 0

    proto = onnx.load_from_string(blob)
    onnx.checker.check_model(proto)
    out = proto.graph.output[0].type.tensor_type.shape.dim
    named = [d.dim_param for d in out if d.dim_param]
    assert len(named) == len(set(named)), f"dynamic axes must be distinct, got {named}"


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts) -> None:
    from models.unet_effb4_buildings import pipeline

    assert block_tile_counts(pipeline, "image") == [256, 96, 96, 36]


def test_interval_scores_raise_without_a_true_building() -> None:
    from models.unet_effb4_buildings.train import interval_scores, pooled_scores

    counts = {"inter": 5, "union": 8, "tp": 1, "iou_sum": 0.6, "n_pred": 2, "n_true": 2}
    assert interval_scores(counts) == pooled_scores(counts)
    with pytest.raises(ZeroDivisionError):
        interval_scores({**counts, "tp": 0, "iou_sum": 0, "n_true": 0})
