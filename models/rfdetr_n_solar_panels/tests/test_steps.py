"""Step tests for rfdetr-n-solar-panels.

Each test runs the real @step entrypoint against toy OAM chips + GeoJSON labels. Weights are a random-initialised
RF-DETR Nano in rfdetr's checkpoint format, so the tests are offline; accuracy is not under test. Telemetry sinks
(zenml/mlflow) are no-ops via models/conftest.py. The numpy pre/post-processing is checked against rfdetr's own
exported-runtime helpers, so the serving image (no torch) stays in step with the training stack.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from models.rfdetr_n_solar_panels import evaluation, inference, params, pipeline, tiles

from .conftest import CHIP_SIZE, EMPTY_X, PANELS_PX, TILE_XS, TILE_YS, ZOOM

MODEL_DIR = Path(pipeline.__file__).parent
STAC_ITEM = json.loads((MODEL_DIR / "stac-item.json").read_text(encoding="utf-8"))
TRAIN_OVERRIDES = {"epochs": 1, "batch_size": 2, "grad_accum_steps": 1, "multi_scale": False}


@pytest.fixture(scope="session")
def random_checkpoint() -> bytes:
    from models.rfdetr_n_solar_panels.training import random_init_checkpoint_bytes

    return random_init_checkpoint_bytes(seed=0)


@pytest.fixture(scope="session")
def base_weights(tmp_path_factory: pytest.TempPathFactory, random_checkpoint: bytes) -> str:
    path = tmp_path_factory.mktemp("weights") / "random_init.pth"
    path.write_bytes(random_checkpoint)
    return str(path)


@contextmanager
def _no_telemetry() -> Generator[None]:
    """Module-scoped fixtures run before the function-scoped autouse mocks of models/conftest.py."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "log_metadata", lambda **kwargs: None)
        patch.setattr(pipeline, "mlflow_training_context", lambda *args, **kwargs: nullcontext())
        yield


@pytest.fixture(scope="module")
def split_info(toy_chips: Path, toy_labels: Path) -> dict[str, Any]:
    with _no_telemetry():
        return pipeline.split_dataset.entrypoint(
            dataset_chips={"image": str(toy_chips)}, dataset_labels=str(toy_labels), hyperparameters={"epochs": 1}
        )


@pytest.fixture(scope="module")
def trained_bytes(toy_chips: Path, toy_labels: Path, base_weights: str, split_info: dict[str, Any]) -> bytes:
    """One CPU fine-tune shared by the train/evaluate assertions (the slow part of this module)."""
    with _no_telemetry():
        return pipeline.train_model.entrypoint(
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            base_model_weights=base_weights,
            hyperparameters=TRAIN_OVERRIDES,
            split_info=split_info,
            num_classes=1,
        )


class StubSession:
    """An onnxruntime-like session that puts one confident box over the first toy panel and junk elsewhere."""

    def __init__(self, score_logit: float = 6.0) -> None:
        self.score_logit = score_logit

    def get_inputs(self) -> list[Any]:
        return [type("Node", (), {"name": "input", "shape": [1, 3, 384, 384]})()]

    def get_outputs(self) -> list[Any]:
        return [type("Node", (), {"name": "labels"})(), type("Node", (), {"name": "dets"})()]

    def run(self, _names: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert feeds["input"].shape == (1, 3, 384, 384)
        dets = np.full((1, 300, 4), 0.5, dtype=np.float32)
        logits = np.full((1, 300, 2), -9.0, dtype=np.float32)
        x1, y1, x2, y2 = PANELS_PX[0]
        dets[0, 0] = [
            (x1 + x2) / 2 / CHIP_SIZE,
            (y1 + y2) / 2 / CHIP_SIZE,
            (x2 - x1) / CHIP_SIZE,
            (y2 - y1) / CHIP_SIZE,
        ]
        logits[0, 0, 0] = self.score_logit
        logits[0, 1, 1] = self.score_logit  # a confident no-object slot must never become a feature
        return [logits, dets]  # deliberately in the order of get_outputs, not (dets, labels)


# --- STAC item <-> code ---------------------------------------------------------------------------------------------


def test_example_dataset_is_compatible(generate_toy_dataset: dict[str, Path]) -> None:
    import pystac

    from fair.stac.validators import validate_compatibility

    model = pystac.Item.from_file(str(MODEL_DIR / "stac-item.json"))
    dataset = pystac.Item.from_file(str(generate_toy_dataset["dataset_stac_item"]))
    assert validate_compatibility(model, dataset) == []


def test_defaults_match_stac_item() -> None:
    declared = STAC_ITEM["properties"]["mlm:hyperparameters"]
    training = {k.removeprefix("training."): v for k, v in declared.items() if k.startswith("training.")}
    inference_defaults = {k.removeprefix("inference."): v for k, v in declared.items() if k.startswith("inference.")}
    assert training == params.TRAINING_DEFAULTS
    assert inference_defaults == params.INFERENCE_DEFAULTS
    spec = {entry["key"]: entry for entry in STAC_ITEM["properties"]["fair:hyperparameters_spec"]}
    assert set(spec) == set(params.TRAINING_DEFAULTS) | set(params.INFERENCE_DEFAULTS)
    for key, entry in spec.items():
        assert entry["default"] == {**params.TRAINING_DEFAULTS, **params.INFERENCE_DEFAULTS}[key], key
    assert spec["max_detections"]["max"] == params.NUM_QUERIES
    assert set(STAC_ITEM["properties"]["fair:split_spec"].items()) >= {
        ("strategy", "spatial"),
        ("default_ratio", params.TRAINING_DEFAULTS["val_ratio"]),
        ("seed", params.TRAINING_DEFAULTS["split_seed"]),
        ("block_size", params.TRAINING_DEFAULTS["block_size"]),
    }
    assert {m["key"] for m in STAC_ITEM["properties"]["fair:metrics_spec"]} == set(pipeline.METRIC_KEYS)
    assert STAC_ITEM["properties"]["mlm:input"][0]["input"]["shape"] == [
        1,
        3,
        inference.INPUT_SIZE,
        inference.INPUT_SIZE,
    ]
    assert STAC_ITEM["properties"]["mlm:output"][0]["name"] == inference.DETS_OUTPUT
    assert STAC_ITEM["properties"]["mlm:output"][1]["name"] == inference.LOGITS_OUTPUT
    assert STAC_ITEM["properties"]["mlm:output"][2]["classification:classes"][0]["value"] == inference.CLASS_VALUE


def test_parse_params_accepts_prefixes_and_ignores_unknown_keys() -> None:
    cfg = params.parse_inference_params({"inference.confidence_threshold": "0.25", "nms_threshold": 0.9, "foo": 1})
    assert cfg == params.InferenceParams(confidence_threshold=0.25, max_detections=300)
    assert params.parse_inference_params(None) == params.InferenceParams(0.5, 300)
    train = params.parse_train_params({"epochs": "3", "use_ema": "false", "multi_scale": 0})
    assert (train.epochs, train.use_ema, train.multi_scale) == (3, False, False)
    with pytest.raises(ValueError, match="confidence_threshold"):
        params.parse_inference_params({"confidence_threshold": 1.5})
    with pytest.raises(ValueError, match="max_detections"):
        params.parse_inference_params({"max_detections": 0})
    with pytest.raises(ValueError, match="epochs"):
        params.parse_train_params({"epochs": 2.5})


# --- split ------------------------------------------------------------------------------------------------------------


def test_split_dataset(toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any]) -> None:
    kwargs = {
        "dataset_chips": {"image": str(toy_chips)},
        "dataset_labels": str(toy_labels),
        "hyperparameters": base_hyperparameters,
    }
    info = pipeline.split_dataset.entrypoint(**kwargs)

    assert info["strategy"] == "spatial"
    assert 0 < info["val_ratio"] < 1
    assert info["train_count"] > 0
    assert info["val_count"] > 0
    assert info["train_count"] + info["val_count"] == len(list(toy_chips.glob("*.tif")))
    assert set(info["train_chip_names"]).isdisjoint(info["val_chip_names"])
    assert info["train_count"] == len(info["train_chip_names"])
    assert info["val_count"] == len(info["val_chip_names"])
    assert pipeline.split_dataset.entrypoint(**kwargs) == info

    # Whole blocks move together: no block is cut between train and val.
    def block(name: str) -> tuple[int, int, int]:
        x, y, z = tiles.parse_tile(name)
        return x // info["block_size"], y // info["block_size"], z

    assert {block(n) for n in info["train_chip_names"]}.isdisjoint({block(n) for n in info["val_chip_names"]})


def test_split_dataset_rejects_unnamed_chips(tmp_path: Path, toy_chips: Path) -> None:
    import shutil

    bad = tmp_path / "chips"
    bad.mkdir()
    shutil.copy(next(toy_chips.glob("*.tif")), bad / "chip_0001.tif")
    with pytest.raises(ValueError, match="OAM-<x>-<y>-<z>"):
        pipeline.split_dataset.entrypoint(dataset_chips={"image": str(bad)}, dataset_labels="", hyperparameters={})


def test_spatial_split_needs_two_blocks() -> None:
    names = [f"OAM-{x}-{y}-21.tif" for x in (8, 9) for y in (8, 9)]  # one 4x4 block
    with pytest.raises(ValueError, match="two 4x4-tile blocks"):
        tiles.spatial_split(names, 0.2, 42, 4)
    train, val = tiles.spatial_split(names, 0.5, 42, 1)
    assert sorted(train + val) == sorted(names) and val


# --- labels -> boxes --------------------------------------------------------------------------------------------------


def test_labels_for_chips(toy_chips: Path, toy_labels: Path) -> None:
    from models.rfdetr_n_solar_panels.training import labels_for_chips

    names = [p.name for p in tiles.chip_paths(toy_chips)]
    boxes = labels_for_chips(toy_chips, toy_labels / "labels.geojson", names)
    assert set(boxes) == set(names)
    for name in names:
        x, _, _ = tiles.parse_tile(name)
        expected = [] if x == EMPTY_X else sorted(PANELS_PX)
        got = sorted(tuple(round(v) for v in box) for box in boxes[name])
        assert got == expected, name


# --- train / evaluate / export ----------------------------------------------------------------------------------------


def test_train_model(trained_bytes: bytes, random_checkpoint: bytes) -> None:
    import torch

    assert isinstance(trained_bytes, bytes)
    trained = torch.load(io.BytesIO(trained_bytes), map_location="cpu", weights_only=True)
    base = torch.load(io.BytesIO(random_checkpoint), map_location="cpu", weights_only=True)
    assert {"model", "args", "model_name", "model_config"} <= set(trained)
    assert trained["model_name"] == "RFDETRNano"
    assert trained["model_config"]["num_classes"] == 1
    assert trained["args"]["class_names"] == ["solar_panel"]
    assert trained["args"]["dataset_dir"] is None and trained["args"]["output_dir"] is None
    assert trained["model"].keys() == base["model"].keys()
    assert trained["model"]["class_embed.bias"].shape == base["model"]["class_embed.bias"].shape
    assert any(not torch.equal(trained["model"][k], base["model"][k]) for k in trained["model"])


def test_train_model_requires_single_class(
    toy_chips: Path, toy_labels: Path, base_weights: str, split_info: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="single-class"):
        pipeline.train_model.entrypoint(
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            base_model_weights=base_weights,
            hyperparameters=TRAIN_OVERRIDES,
            split_info=split_info,
            num_classes=2,
        )


def test_evaluate_model(
    trained_bytes: bytes,
    toy_chips: Path,
    toy_labels: Path,
    split_info: dict[str, Any],
    base_weights: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baselines: list[dict[str, Any]] = []
    monkeypatch.setattr(pipeline, "log_baseline_metrics", baselines.append)
    metrics = pipeline.evaluate_model.entrypoint(
        trained_model=trained_bytes,
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters=TRAIN_OVERRIDES,
        split_info=split_info,
        base_model_weights=base_weights,
    )
    assert set(metrics) == set(pipeline.METRIC_KEYS)
    assert all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in metrics.values())
    # The base checkpoint is scored on the same val split with the same keys, so the platform can show the change.
    assert len(baselines) == 1
    assert set(baselines[0]) == set(metrics)
    assert all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in baselines[0].values())


def test_export_onnx(random_checkpoint: bytes, base_hyperparameters: dict[str, Any], tmp_path: Path) -> None:
    import onnx
    import onnxruntime as ort
    import torch

    from models.rfdetr_n_solar_panels.training import build_detector, write_checkpoint

    onnx_bytes = pipeline.export_onnx.entrypoint(trained_model=random_checkpoint, hyperparameters=base_hyperparameters)

    assert isinstance(onnx_bytes, bytes)
    proto = onnx.load_from_string(onnx_bytes)
    onnx.checker.check_model(proto)
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    (node,) = session.get_inputs()
    assert node.shape == [1, 3, 384, 384]
    assert {o.name for o in session.get_outputs()} == {inference.DETS_OUTPUT, inference.LOGITS_OUTPUT}

    rng = np.random.default_rng(0)
    batch = inference.preprocess_array(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    dets, logits = inference.run_session(session, batch)
    assert dets.shape == (1, 300, 4) and logits.shape == (1, 300, 2)
    assert np.all((dets >= 0) & (dets <= 1))

    # The graph reproduces the torch model it was exported from.
    module = build_detector(write_checkpoint(random_checkpoint, tmp_path), "cpu").model.model.eval()
    with torch.no_grad():
        out = module(torch.from_numpy(batch))
    np.testing.assert_allclose(dets, out["pred_boxes"].numpy(), atol=1e-3)
    np.testing.assert_allclose(logits, out["pred_logits"].numpy(), atol=1e-3)


# --- numpy pre/post-processing parity with rfdetr -------------------------------------------------------------------


@pytest.mark.parametrize("size", [(256, 256), (300, 200), (384, 384), (512, 640)])
def test_preprocess_matches_rfdetr(size: tuple[int, int]) -> None:
    from PIL import Image
    from rfdetr.export._runtime.preprocess import preprocess_to_nchw

    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
    ours = inference.preprocess_array(rgb)
    theirs = preprocess_to_nchw(Image.fromarray(rgb), inference.INPUT_SIZE, inference.INPUT_SIZE)
    assert ours.shape == theirs.shape == (1, 3, 384, 384)
    # float32 rounding of the resize differs between platforms (Linux CI showed 3e-5 on 0.04% of the pixels);
    # 1e-4 in z-score units is 0.006 of an 8-bit level.
    np.testing.assert_allclose(ours, theirs, atol=1e-4)


@pytest.mark.parametrize("threshold", [0.0, 0.3, 0.5])
def test_decode_matches_rfdetr(threshold: float) -> None:
    from rfdetr.export._runtime.decode import decode_detections

    rng = np.random.default_rng(2)
    dets = rng.uniform(0.0, 1.0, (300, 4)).astype(np.float32)
    logits = rng.normal(0.0, 3.0, (300, 2)).astype(np.float32)
    width, height = 256, 256
    ours = inference.decode(dets, logits, threshold, 300)
    theirs = decode_detections(dets, logits, (width, height), threshold=threshold, num_select=300)
    keep = theirs.class_id == inference.CLASS_INDEX
    expected_boxes = np.clip(theirs.xyxy[keep] / np.array([width, height, width, height], dtype=np.float32), 0, 1)
    assert len(ours) == int(keep.sum()) > 0
    np.testing.assert_allclose(ours[:, 4], theirs.confidence[keep], atol=1e-6)
    np.testing.assert_allclose(ours[:, :4], expected_boxes, atol=1e-5)
    assert np.all(np.diff(ours[:, 4]) <= 0)
    assert np.all(ours[:, 4] > threshold)


def test_decode_caps_and_filters() -> None:
    dets = np.tile(np.array([0.5, 0.5, 0.2, 0.2], dtype=np.float32), (300, 1))
    logits = np.full((300, 2), -9.0, dtype=np.float32)
    logits[:5, 0] = [4.0, 3.0, 2.0, 1.0, 0.0]  # sigmoid 0.982, 0.953, 0.881, 0.731, 0.5
    logits[7, 1] = 9.0  # confident no-object slot: never a panel
    rows = inference.decode(dets, logits, 0.5, 300)
    assert len(rows) == 4  # 0.5 is not strictly above 0.5
    assert len(inference.decode(dets, logits, 0.0, 3)) == 2  # top-3 pairs include the 9.0 no-object slot
    assert inference.postprocess((dets, logits), {"confidence_threshold": 0.9}).shape == (2, 5)


# --- predict / serving ------------------------------------------------------------------------------------------------


def test_predict_returns_georeferenced_polygons(toy_chips: Path) -> None:
    import pystac

    from fair.stac.validators import validate_predictions_geojson

    result = pipeline.predict(StubSession(), {"image": str(toy_chips)}, {"confidence_threshold": 0.5, "foo": "bar"})
    chips = list(toy_chips.glob("*.tif"))
    assert result["type"] == "FeatureCollection"
    assert len(result["features"]) == len(chips)  # one confident box per chip, the no-object slot dropped
    feature = result["features"][0]
    assert feature["geometry"]["type"] == "Polygon"
    assert feature["properties"] == {"class": 1, "confidence": round(1 / (1 + np.exp(-6.0)), 4)}
    ring = feature["geometry"]["coordinates"][0]
    assert len(ring) == 5 and ring[0] == ring[-1]
    assert all(-180 <= lon <= 180 and -90 <= lat <= 90 for lon, lat in ring)
    item = pystac.Item.from_file(str(MODEL_DIR / "stac-item.json"))
    assert validate_predictions_geojson(result, item) == []

    # The box lands on the first toy panel of its chip (within one pixel after the round trip).
    import mercantile

    name = sorted(p.name for p in chips)[0]
    x, y, z = tiles.parse_tile(name)
    bounds = mercantile.bounds(x, y, z)
    lons = [p[0] for p in ring]
    lats = [p[1] for p in ring]
    px_lon = (bounds.east - bounds.west) / CHIP_SIZE
    px_lat = (bounds.north - bounds.south) / CHIP_SIZE
    x1, y1, x2, y2 = PANELS_PX[0]
    assert abs((min(lons) - bounds.west) / px_lon - x1) < 1
    assert abs((max(lons) - bounds.west) / px_lon - x2) < 1
    assert abs((bounds.north - max(lats)) / px_lat - y1) < 1
    assert abs((bounds.north - min(lats)) / px_lat - y2) < 1


def test_predict_threshold_zero_emits_features_everywhere(toy_chips: Path) -> None:
    result = pipeline.predict(StubSession(score_logit=-20.0), {"image": str(toy_chips)}, {"confidence_threshold": 0})
    assert len(result["features"]) > 0
    strict = pipeline.predict(StubSession(score_logit=-20.0), {"image": str(toy_chips)}, {})
    assert strict["features"] == []


def test_predict_without_chips_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        pipeline.predict(StubSession(), {"image": str(tmp_path)}, {})


def test_run_inference(toy_chips: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import fair.serve.base

    monkeypatch.setattr(fair.serve.base, "load_session", lambda _uri: StubSession())
    result = pipeline.run_inference.entrypoint("file:///nowhere.onnx", {"image": str(toy_chips)}, {})
    assert result["type"] == "FeatureCollection" and result["features"]


def test_preprocess_reads_mercator_chips_without_crs(tmp_path: Path) -> None:
    import rasterio

    name = f"OAM-{TILE_XS[0]}-{TILE_YS[0]}-{ZOOM}.tif"
    pixels = np.zeros((3, 64, 48), dtype=np.uint8)
    with rasterio.open(tmp_path / name, "w", driver="GTiff", width=48, height=64, count=3, dtype="uint8") as dst:
        dst.write(pixels)
    rgb, transform, crs = inference.read_chip(tmp_path / name)
    assert rgb.shape == (64, 48, 3) and crs == inference.WEB_MERCATOR
    assert transform.a > 0 and transform.e < 0
    assert inference.preprocess(tmp_path / name).shape == (1, 3, 384, 384)
    ring = inference.box_ring_wgs84(np.array([0.0, 0.0, 1.0, 1.0]), 48, 64, transform, crs)
    import mercantile

    bounds = mercantile.bounds(TILE_XS[0], TILE_YS[0], ZOOM)
    assert ring[0] == pytest.approx([bounds.west, bounds.north], abs=1e-6)
    assert ring[2] == pytest.approx([bounds.east, bounds.south], abs=1e-6)


def test_serving_modules_import_without_torch() -> None:
    """The inference image has onnxruntime, numpy and rasterio only: importing `predict` must not pull torch/rfdetr."""
    code = (
        "import sys; import models.rfdetr_n_solar_panels.pipeline as p; "
        "assert callable(p.predict) and callable(p.preprocess) and callable(p.postprocess); "
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'torch', 'torchvision', 'rfdetr', 'pytorch_lightning', 'lightning', 'transformers'}); "
        "assert not bad, bad"
    )
    root = MODEL_DIR.parents[1]
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(root), timeout=600)


# --- evaluation maths -------------------------------------------------------------------------------------------------


def test_score_detections() -> None:
    labels = {"a": [(0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 30.0, 30.0)], "b": []}
    predictions = {
        "a": [((0.0, 0.0, 10.0, 10.0), 0.9), ((20.0, 20.0, 29.0, 29.0), 0.8), ((50.0, 50.0, 60.0, 60.0), 0.7)],
        "b": [((1.0, 1.0, 5.0, 5.0), 0.6)],
    }
    scores = evaluation.score_detections(predictions, labels, 0.5)
    assert scores["precision"] == pytest.approx(2 / 4)
    assert scores["recall"] == pytest.approx(1.0)
    assert scores["f1"] == pytest.approx(2 * 0.5 * 1.0 / 1.5)
    assert scores["map50"] == pytest.approx(1.0)  # both true positives outrank every false positive
    strict = evaluation.score_detections(predictions, labels, 0.85)
    assert (strict["precision"], strict["recall"]) == (1.0, 0.5)
    empty = evaluation.score_detections({"a": [], "b": []}, labels, 0.5)
    assert (empty["precision"], empty["recall"], empty["f1"], empty["map50"]) == (0.0, 0.0, 0.0, 0.0)
