"""Step tests for rfdetr-n-solar-panels.

Each test runs the real @step entrypoint against toy OAM chips + GeoJSON labels. Weights are a random-initialised
RF-DETR Nano in rfdetr's checkpoint format, so the tests are offline; accuracy is not under test. Telemetry sinks
(zenml/mlflow) are no-ops via models/conftest.py. The library's own tests cover the numpy pre/post-processing parity
with rfdetr; here the item and the pack are checked against the library.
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
from fair_solar import params, tiles
from fair_solar.inference import CLASS_VALUE, DETS_OUTPUT, INPUT_SIZE, LOGITS_OUTPUT

from models.rfdetr_n_solar_panels import pipeline

from .conftest import CHIP_SIZE, PANELS_PX

MODEL_DIR = Path(pipeline.__file__).parent
STAC_ITEM = json.loads((MODEL_DIR / "stac-item.json").read_text(encoding="utf-8"))
# The fixed keys are not item parameters; the library accepts them as overrides, which keeps the CPU fine-tune short.
TRAIN_OVERRIDES = {"epochs": 1, "batch_size": 2, "grad_accum_steps": 1, "multi_scale": False}


@pytest.fixture(scope="session")
def random_checkpoint() -> bytes:
    from fair_solar.training import random_init_checkpoint_bytes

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
        patch.setattr(pipeline, "log_loss_history", lambda *args: None)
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


# --- STAC item <-> library ------------------------------------------------------------------------------------------


def test_example_dataset_is_compatible(generate_toy_dataset: dict[str, Path]) -> None:
    import pystac

    from fair.stac.validators import validate_compatibility

    model = pystac.Item.from_file(str(MODEL_DIR / "stac-item.json"))
    dataset = pystac.Item.from_file(str(generate_toy_dataset["dataset_stac_item"]))
    assert validate_compatibility(model, dataset) == []


def test_item_matches_library() -> None:
    declared = STAC_ITEM["properties"]["mlm:hyperparameters"]
    training = {k.removeprefix("training."): v for k, v in declared.items() if k.startswith("training.")}
    inference_defaults = {k.removeprefix("inference."): v for k, v in declared.items() if k.startswith("inference.")}
    assert training == params.TRAINING_DEFAULTS
    assert inference_defaults == params.INFERENCE_DEFAULTS
    assert len(declared) <= 10
    spec = {entry["key"]: entry for entry in STAC_ITEM["properties"]["fair:hyperparameters_spec"]}
    assert set(spec) == set(params.TRAINING_DEFAULTS) | set(params.INFERENCE_DEFAULTS)
    for key, entry in spec.items():
        assert entry["default"] == {**params.TRAINING_DEFAULTS, **params.INFERENCE_DEFAULTS}[key], key
    assert spec["max_detections"]["max"] == params.NUM_QUERIES
    assert set(STAC_ITEM["properties"]["fair:split_spec"].items()) >= {
        ("strategy", "spatial"),
        ("default_ratio", params.TRAINING_DEFAULTS["val_ratio"]),
        ("seed", params.FIXED_TRAINING["split_seed"]),
        ("block_size", params.TRAINING_DEFAULTS["block_size"]),
    }
    assert {m["key"] for m in STAC_ITEM["properties"]["fair:metrics_spec"]} == set(pipeline.METRIC_KEYS)
    assert STAC_ITEM["properties"]["mlm:input"][0]["input"]["shape"] == [1, 3, INPUT_SIZE, INPUT_SIZE]
    assert STAC_ITEM["properties"]["mlm:output"][0]["name"] == DETS_OUTPUT
    assert STAC_ITEM["properties"]["mlm:output"][1]["name"] == LOGITS_OUTPUT
    assert STAC_ITEM["properties"]["mlm:output"][2]["classification:classes"][0]["value"] == CLASS_VALUE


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


def test_export_onnx(random_checkpoint: bytes, base_hyperparameters: dict[str, Any], toy_chips: Path) -> None:
    import onnx
    import onnxruntime as ort

    onnx_bytes = pipeline.export_onnx.entrypoint(trained_model=random_checkpoint, hyperparameters=base_hyperparameters)

    assert isinstance(onnx_bytes, bytes)
    onnx.checker.check_model(onnx.load_from_string(onnx_bytes))
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    (node,) = session.get_inputs()
    assert node.shape == [1, 3, 384, 384]
    assert {o.name for o in session.get_outputs()} == {DETS_OUTPUT, LOGITS_OUTPUT}
    # The item's pre/post-processing functions wrap the graph: chip -> input batch -> (dets, labels) -> boxes.
    batch = pipeline.preprocess(next(iter(sorted(toy_chips.glob("*.tif")))))
    assert batch.shape == (1, 3, 384, 384) and batch.dtype == np.float32
    outputs = session.run(None, {node.name: batch})
    rows = pipeline.postprocess(tuple(outputs), {"confidence_threshold": 0.0})
    assert rows.shape[1] == 5 and np.all((rows[:, :4] >= 0) & (rows[:, :4] <= 1))


# --- predict / serving ------------------------------------------------------------------------------------------------


def test_predict_returns_valid_predictions(toy_chips: Path) -> None:
    import pystac

    from fair.stac.validators import validate_predictions_geojson

    result = pipeline.predict(StubSession(), {"image": str(toy_chips)}, {"confidence_threshold": 0.5, "foo": "bar"})
    chips = list(toy_chips.glob("*.tif"))
    assert result["type"] == "FeatureCollection"
    assert len(result["features"]) == len(chips)  # one confident box per chip, the no-object slot dropped
    feature = result["features"][0]
    assert feature["geometry"]["type"] == "Polygon"
    assert feature["properties"] == {"class": 1, "confidence": round(1 / (1 + np.exp(-6.0)), 4)}
    item = pystac.Item.from_file(str(MODEL_DIR / "stac-item.json"))
    assert validate_predictions_geojson(result, item) == []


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


def test_serving_module_imports_without_torch() -> None:
    """The inference image has onnxruntime, numpy, rasterio and fair_solar's serving core: importing `predict.py` and
    running its postprocess (which imports `fair_solar.inference`) must not pull torch/rfdetr."""
    code = (
        "import sys; import numpy as np; import models.rfdetr_n_solar_panels.predict as p; "
        "assert callable(p.predict) and callable(p.preprocess) and callable(p.postprocess); "
        "boxes = p.postprocess((np.zeros((1, 300, 4), np.float32), np.zeros((1, 300, 2), np.float32)), {}); "
        "assert boxes.shape[1] == 5 and 'fair_solar.inference' in sys.modules; "
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'torch', 'torchvision', 'rfdetr', 'pytorch_lightning', 'lightning', 'transformers'}); "
        "assert not bad, bad"
    )
    root = MODEL_DIR.parents[1]
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(root), timeout=600)
