"""Step and serving tests for retinanet-tree-groups.

Each test runs the real @step entrypoint or serving function on the toy OAM chips and OSM labels. The start
weights are a random two-class RetinaNet, so the tests are offline and the 129 MB base checkpoint is never
downloaded. Accuracy is not under test. Telemetry sinks (zenml/mlflow) are no-ops via models/conftest.py.
"""

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pystac
import pytest
import torch
from fair_trees.georef import parse_oam_name, tile_bounds_4326
from fair_trees.params import MAX_WINDOW_OVERLAP, THRESHOLDS_KEY, WINDOWS_KEY, parse_inference_params
from fair_trees.train import build_model, checkpoint_num_classes

from fair.stac.validators import validate_hyperparameters, validate_predictions_geojson

REPO_ROOT = Path(__file__).parents[3]
ITEM = json.loads((Path(__file__).parents[1] / "stac-item.json").read_text())
METRIC_KEYS = {entry["key"] for entry in ITEM["properties"]["fair:metrics_spec"]}
COUNT_KEYS = {"test_trees", "test_tree_groups"}
BASE_WINDOWS = {"window_m": 60.0, "group_window_m": 120.0}
DEFAULT_THRESHOLD = ITEM["properties"]["mlm:hyperparameters"]["inference.confidence_threshold"]
TREES_PER_CHIP, GROUPS_PER_CHIP = 3, 1  # see conftest.py
DEFAULT_PARAMS = {"confidence_threshold": DEFAULT_THRESHOLD}
# The random model scores every box near 0.02: below the item's default threshold, above 0.
EVERY_BOX = {"confidence_threshold": 0.0}
SMOKE_TEST_PARAMS = {"confidence_threshold": 0.5, "iou_threshold": 0.45, "min_class_value": 1}  # scripts/ sends these


@pytest.fixture(scope="session")
def random_checkpoint() -> bytes:
    torch.manual_seed(0)
    buffer = io.BytesIO()
    torch.save(build_model(None, trainable_layers=0, num_classes=2).state_dict(), buffer)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def base_weights(tmp_path_factory: pytest.TempPathFactory, random_checkpoint: bytes) -> str:
    path = tmp_path_factory.mktemp("weights") / "random_init.pt"
    path.write_bytes(random_checkpoint)
    return str(path)


@pytest.fixture(scope="session")
def onnx_model(tmp_path_factory: pytest.TempPathFactory, random_checkpoint: bytes) -> Path:
    from models.retinanet_tree_groups.pipeline import export_onnx

    # The model's own threshold is 0, so any prediction that keeps nothing was served at another threshold.
    onnx_bytes = export_onnx.entrypoint(
        trained_model=random_checkpoint,
        hyperparameters={},
        recommended_inference_params={"confidence_threshold": 0.0},
    )
    path = tmp_path_factory.mktemp("onnx") / "model.onnx"
    path.write_bytes(onnx_bytes)
    return path


@pytest.fixture(scope="session")
def session(onnx_model: Path) -> Any:
    import onnxruntime as ort

    return ort.InferenceSession(str(onnx_model), providers=["CPUExecutionProvider"])


@pytest.fixture(scope="session")
def split_info(toy_chips: Path) -> dict[str, Any]:
    """A split of single chips that don't touch, so each is a mosaic of its own and is predicted in one window. The two
    test chips lie in 2 x 2 tile blocks that don't touch either, the fewest an interval needs."""
    names = sorted(p.name for p in toy_chips.glob("*.tif"))
    sides = {"train": (0, 2, 4, 6), "val": (8, 10), "test": (12, 16)}
    info: dict[str, Any] = {"strategy": "spatial", "seed": 42, "block_size": 2}
    for side, picked in sides.items():
        info |= {f"{side}_chip_names": [names[i] for i in picked], f"{side}_count": len(picked)}
    return info


@pytest.fixture(scope="session")
def one_chip(tmp_path_factory: pytest.TempPathFactory, toy_chips: Path) -> Path:
    """A directory with one toy chip: one window per prediction, for tests that need features, not many."""
    chips = tmp_path_factory.mktemp("one_chip")
    shutil.copy(sorted(toy_chips.glob("*.tif"))[0], chips)
    return chips


@pytest.fixture()
def library_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, dict[str, Any]]]:
    """The chips path and params each predict call hands the library; the library itself is not run."""
    calls: list[tuple[Path, dict[str, Any]]] = []

    def predict_session(session: Any, input_images: Path, params: dict[str, Any], bbox: Any = None) -> dict[str, Any]:
        calls.append((input_images, params))
        return {"type": "FeatureCollection", "features": []}

    monkeypatch.setattr("fair_trees.serve.predict_session", predict_session)
    return calls


# Scores of the stand-in network's boxes.
STUB_SCORES = {"tree": 0.9975, "in_group": 0.9975, "group": 0.9975, "false_group": 0.9975}
FALSE_GROUP_PX = (10.0, 200.0, 50.0, 250.0)  # a group box no label matches, clear of every tree's centre


def _stub_outputs(
    input_hw: tuple[int, int], boxes_per_class: tuple[list[tuple[Any, float]], ...], window: Any, scale: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`boxes`, `scores` and `labels` of one window: the (box in mosaic px, score) pairs of `boxes_per_class`, moved to
    input pixels and clipped to the input as the graph does."""
    shift = np.array([window.x, window.y, window.x, window.y], np.float32)
    factor = np.array([scale.scale_x, scale.scale_y, scale.scale_x, scale.scale_y], np.float32)
    height, width = input_hw
    found = [
        (np.clip((np.asarray(box, np.float32) - shift) * factor, 0, [width, height, width, height]), score, label)
        for label, boxes in enumerate(boxes_per_class, start=1)
        for box, score in boxes
    ]
    boxes, scores, labels = zip(*found, strict=True)
    return np.array([boxes], np.float32), np.array([scores], np.float32), np.array([labels], np.int64)


class StubNetwork:
    """A network stand-in for the chips of `split_info`: every labelled tree and tree group, one more tree centred in
    each group, and one group box no label matches. Keyed by the network input, so it serves any window of the serving
    grids. `scores` sets the score of each kind of box, per split."""

    def __init__(self, windows: dict[bytes, tuple[str, Any]], scores: dict[str, dict[str, float]]) -> None:
        self._windows, self._scores = windows, scores
        self.calls = 0

    def __call__(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.calls += 1
        split, outputs = self._windows[np.ascontiguousarray(batch, np.float32).tobytes()]
        return outputs({**STUB_SCORES, **self._scores.get(split, {})})


@pytest.fixture(scope="session")
def stub_network(toy_chips: Path, toy_labels: Path, split_info: dict[str, Any]) -> Any:
    """`StubNetwork`, needing only the scores."""
    from fair_trees.dataset import load_fair_dataset
    from fair_trees.evaluate import region_units
    from fair_trees.preprocess import resize_window
    from fair_trees.serve import _grid

    from models.retinanet_tree_groups import pipeline

    params = pipeline._serving_params()
    windows: dict[bytes, tuple[str, Any]] = {}
    for split in ("train", "val", "test"):
        chips = [toy_chips / name for name in split_info[f"{split}_chip_names"]]
        regions = load_fair_dataset(chips, next(toy_labels.glob("*.geojson")))
        for unit, group_unit in zip(region_units(regions, label=1), region_units(regions, label=2), strict=True):
            mosaic, trees, group = unit.mosaic, unit.gt_boxes, group_unit.gt_boxes
            side = trees[0, 2] - trees[0, 0]
            cx, cy = (group[0, 0] + group[0, 2]) / 2, (group[0, 1] + group[0, 3]) / 2
            in_group = [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]
            for window_m in (params.window_m, params.group_window_m):
                for w in _grid(mosaic, params, window_m):
                    batch, scale = resize_window(mosaic.rgb[w.y : w.y + w.height, w.x : w.x + w.width])

                    def outputs(
                        s: dict[str, float],
                        hw: tuple[int, int] = batch.shape[2:],
                        trees: Any = trees,
                        group: Any = group,
                        in_group: Any = in_group,
                        w: Any = w,
                        scale: Any = scale,
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                        tree_boxes = [*((box, s["tree"]) for box in trees), (in_group, s["in_group"])]
                        group_boxes = [*((box, s["group"]) for box in group), (FALSE_GROUP_PX, s["false_group"])]
                        return _stub_outputs(hw, (tree_boxes, group_boxes), w, scale)

                    windows[batch.tobytes()] = (split, outputs)
    return lambda **scores: StubNetwork(windows, scores)


@pytest.fixture(scope="session")
def stub_run_fn(stub_network: Any) -> StubNetwork:
    return stub_network()


class _StubSession:
    """The onnxruntime session surface fair_trees.serve uses, answering with `stub_run_fn`."""

    def __init__(self, run: Any) -> None:
        self._run = run

    def get_inputs(self) -> list[Any]:
        return [type("Input", (), {"name": "image"})()]

    def get_outputs(self) -> list[Any]:
        return [type("Output", (), {"name": name})() for name in ("boxes", "scores", "labels")]

    def get_modelmeta(self) -> Any:
        return type("Meta", (), {"custom_metadata_map": {WINDOWS_KEY: json.dumps(BASE_WINDOWS)}})()

    def run(self, names: list[str], feeds: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._run(feeds["image"])


def _split(chips: Path, labels: Path, hyperparameters: dict[str, Any]) -> dict[str, Any]:
    from models.retinanet_tree_groups.pipeline import split_dataset

    return split_dataset.entrypoint(
        dataset_chips={"image": str(chips)}, dataset_labels=str(labels), hyperparameters=hyperparameters
    )


def _state(checkpoint: bytes) -> dict[str, torch.Tensor]:
    return torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)


def test_split_dataset(toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any]) -> None:
    info = _split(toy_chips, toy_labels, base_hyperparameters)

    sides = [info[f"{side}_chip_names"] for side in ("train", "val", "test")]
    assert [info[f"{side}_count"] for side in ("train", "val", "test")] == [len(side) for side in sides]
    assert all(sides)
    assert sum(len(side) for side in sides) + info["left_out_count"] == len(list(toy_chips.glob("*.tif")))
    assert info["strategy"] == "spatial" and info["seed"] >= 42
    # Apart: no shared chip, and no train or val chip within the gap around a test chip.
    columns = [{parse_oam_name(name)[0] for name in side} for side in sides]
    assert columns[0].isdisjoint(columns[1])
    assert min(abs(x - test) for x in columns[0] | columns[1] for test in columns[2]) > info["gap_tiles"] >= 1
    assert _split(toy_chips, toy_labels, base_hyperparameters) == info


def test_split_refuses_a_dataset_too_small(
    toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any], tmp_path: Path
) -> None:
    for chip in sorted(toy_chips.glob("*.tif"))[:6]:
        shutil.copy(chip, tmp_path)

    with pytest.raises(ValueError, match="label a larger area"):
        _split(tmp_path, toy_labels, base_hyperparameters)


def test_split_dataset_counts_only_oam_named_chips(
    toy_chips: Path, toy_labels: Path, base_hyperparameters: dict[str, Any], tmp_path: Path
) -> None:
    chips = tmp_path / "chips"
    shutil.copytree(toy_chips, chips)
    shutil.copyfile(next(toy_chips.glob("*.tif")), chips / "extra.tif")

    # The library does not read a chip whose name is not OAM-x-y-z.
    assert _split(chips, toy_labels, base_hyperparameters) == _split(toy_chips, toy_labels, base_hyperparameters)


def test_train_model(
    toy_chips: Path,
    toy_labels: Path,
    base_weights: str,
    random_checkpoint: bytes,
    base_hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from models.retinanet_tree_groups import pipeline

    logged: list[dict[str, Any]] = []
    monkeypatch.setattr(pipeline, "log_metadata", lambda metadata: logged.append(metadata))
    checkpoint, point_crowns = pipeline.train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=base_weights,
        hyperparameters=base_hyperparameters,
        split_info=split_info,
        num_classes=2,
    )

    assert isinstance(checkpoint, bytes)
    returned, base = _state(checkpoint), _state(random_checkpoint)
    assert checkpoint_num_classes(returned) == 2
    # One epoch teaches the random model nothing: no val label is found before or after, so the base weights come back.
    assert returned.keys() == base.keys()
    assert all(torch.equal(returned[key], base[key]) for key in base)
    assert logged == [{"fair/finetune_reverted_to_baseline": True, "fair/finetune_delta": 0.0}]
    # Every toy tree point has a diameter, so the library sizes none.
    assert point_crowns == {}


def _stub_fine_tune(best: Path, **result: Any) -> tuple[list[Any], Any]:
    """A `fine_tune` stand-in returning `best` as the best checkpoint, and the calls it got."""
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    fields = {
        "best_checkpoint": best,
        "history": [],
        "point_crowns": None,
        "best_epoch": 0,
        "start_metrics": {"val/f1_max": 0.0},
    }

    def fine_tune(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return type("Result", (), {**fields, **result})()

    return calls, fine_tune


@pytest.mark.parametrize(
    ("best_epoch", "metadata"),
    [
        pytest.param(1, [], id="an-epoch-beats-the-base"),
        pytest.param(
            None,
            [{"fair/finetune_reverted_to_baseline": True, "fair/finetune_delta": pytest.approx(-0.1)}],
            id="no-epoch-beats-the-base",
        ),
    ],
)
def test_train_model_logs_when_the_base_is_kept(
    best_epoch: int | None,
    metadata: list[dict[str, Any]],
    toy_chips: Path,
    toy_labels: Path,
    base_weights: str,
    base_hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import mlflow

    from models.retinanet_tree_groups import pipeline

    best = tmp_path / "best.pt"
    best.write_bytes(b"what the library kept")
    losses = {"train/loss_cls": 1.0, "train/loss_reg": 1.0, "val/loss_cls": 1.0, "val/loss_reg": 1.0}
    history = [{**losses, "val/f1_max": f1} for f1 in (0.2, 0.4)]
    _, fine_tune = _stub_fine_tune(best, history=history, best_epoch=best_epoch, start_metrics={"val/f1_max": 0.5})
    monkeypatch.setattr("fair_trees.train.fine_tune", fine_tune)
    logged: list[dict[str, Any]] = []
    monkeypatch.setattr(pipeline, "log_metadata", lambda metadata: logged.append(metadata))
    metrics: dict[str, float] = {}
    monkeypatch.setattr(mlflow, "log_metric", lambda key, value, **_: metrics.update({key: value}))

    checkpoint, _ = pipeline.train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=base_weights,
        hyperparameters=base_hyperparameters,
        split_info=split_info,
        num_classes=2,
    )

    assert checkpoint == b"what the library kept"
    assert logged == metadata
    assert metrics == {"base_val_f1_max": 0.5}


def test_train_model_passes_every_hyperparameter(
    toy_chips: Path,
    toy_labels: Path,
    base_weights: str,
    random_checkpoint: bytes,
    base_hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from models.retinanet_tree_groups import pipeline

    best = tmp_path / "best.pt"
    best.write_bytes(random_checkpoint)
    calls, fine_tune = _stub_fine_tune(best)
    monkeypatch.setattr("fair_trees.train.fine_tune", fine_tune)
    pipeline.train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=base_weights,
        hyperparameters=base_hyperparameters,
        split_info=split_info,
        num_classes=2,
    )

    # Without it the library validates and stops early at its own defaults (overlap 0.5).
    [(args, kwargs)] = calls
    assert kwargs["val_params"] == pipeline._serving_params()
    # Every key fAIr sends, and the class count: the library reads the training keys it knows and skips the rest.
    assert args[3] == {**base_hyperparameters, "num_classes": 2}
    # The library sizes bare tree points only when fewer than half of them have a diameter.
    assert kwargs["point_crowns"] is True
    # A detection fAIr would show and no label covers is an ignore zone, not background.
    assert kwargs["crown_ignore_score"] == DEFAULT_THRESHOLD
    assert kwargs["keep_start"] is True
    # Each side gets its own chips; the test chips are named as such only.
    given = {"train": args[0], "val": args[1], "test": kwargs["test_chips"]}
    assert {side: [chip.name for chip in chips] for side, chips in given.items()} == {
        side: split_info[f"{side}_chip_names"] for side in given
    }


def test_train_model_returns_sized_labels(
    toy_chips: Path,
    toy_labels: Path,
    base_weights: str,
    random_checkpoint: bytes,
    base_hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from models.retinanet_tree_groups import pipeline

    best = tmp_path / "best.pt"
    best.write_bytes(random_checkpoint)
    folder = tmp_path / "point_crowns"
    folder.mkdir()
    sized = json.loads((toy_labels / "labels.geojson").read_text())
    ignore = {"type": "FeatureCollection", "features": sized["features"][-1:]}
    stats = {"points": 18, "matched": 12}
    for name, content in (("labels", sized), ("ignore", ignore), ("stats", stats)):
        (folder / f"{name}.{'json' if name == 'stats' else 'geojson'}").write_text(json.dumps(content))
    _, fine_tune = _stub_fine_tune(best, point_crowns=folder)
    monkeypatch.setattr("fair_trees.train.fine_tune", fine_tune)

    _, point_crowns = pipeline.train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=base_weights,
        hyperparameters=base_hyperparameters,
        split_info=split_info,
        num_classes=2,
    )

    # The contents, not paths: the steps may run in separate containers.
    assert point_crowns == {"labels": sized, "ignore": ignore, "stats": stats}


@pytest.fixture(scope="session")
def tree_labels(toy_labels: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The toy labels without the tree groups, as most OSM tree data is."""
    collection = json.loads((toy_labels / "labels.geojson").read_text())
    collection["features"] = [f for f in collection["features"] if f["properties"]["tags"]["natural"] == "tree"]
    path = tmp_path_factory.mktemp("tree_labels") / "labels.geojson"
    path.write_text(json.dumps(collection))
    return path


def test_train_model_on_tree_only_data_keeps_tree_group(
    toy_chips: Path,
    tree_labels: Path,
    base_weights: str,
    base_hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
) -> None:
    from models.retinanet_tree_groups.pipeline import train_model

    hyperparameters = {**base_hyperparameters, "batch_size": 2}

    checkpoint, _ = train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(tree_labels),
        base_model_weights=base_weights,
        hyperparameters=hyperparameters,
        split_info=split_info,
        num_classes=2,
    )

    assert checkpoint_num_classes(_state(checkpoint)) == 2


def test_train_model_logs_loss_history(
    toy_chips: Path,
    toy_labels: Path,
    base_weights: str,
    base_hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fair_trees.train

    from models.retinanet_tree_groups import pipeline

    results: list[Any] = []
    real_fine_tune = fair_trees.train.fine_tune

    def fine_tune(*args: Any, **kwargs: Any) -> Any:
        results.append(real_fine_tune(*args, **kwargs))
        return results[-1]

    logged: list[tuple[list[float], list[float]]] = []
    monkeypatch.setattr("fair_trees.train.fine_tune", fine_tune)
    monkeypatch.setattr(pipeline, "log_loss_history", lambda train, val: logged.append((train, val)))
    hyperparameters = {**base_hyperparameters, "epochs": 2, "patience": 5}
    pipeline.train_model.entrypoint(
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        base_model_weights=base_weights,
        hyperparameters=hyperparameters,
        split_info=split_info,
        num_classes=2,
    )

    [history] = [result.history for result in results]
    [(train, val)] = logged
    assert len(history) == len(train) == len(val) == 2
    for row, train_loss, val_loss in zip(history, train, val, strict=True):
        assert train_loss == row["train/loss_cls"] + row["train/loss_reg"]
        assert val_loss == row["val/loss_cls"] + row["val/loss_reg"]


def _evaluate(
    toy_chips: Path,
    labels: Path,
    split_info: dict[str, Any],
    base_weights: str,
    trained_model: bytes,
    params: dict[str, Any] = DEFAULT_PARAMS,
    point_crowns: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from models.retinanet_tree_groups.pipeline import evaluate_model

    return evaluate_model.entrypoint(
        trained_model=trained_model,
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(labels),
        hyperparameters={},
        split_info=split_info,
        base_model_weights=base_weights,
        recommended_inference_params=params,
        class_names=["tree", "tree_group"],
        point_crowns=point_crowns,
    )


@pytest.fixture()
def baseline(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The metrics `evaluate_model` logs for the base model."""
    from models.retinanet_tree_groups import pipeline

    logged: list[dict[str, Any]] = []
    monkeypatch.setattr(pipeline, "log_baseline_metrics", logged.append)
    return logged


@pytest.fixture()
def intervals(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The intervals `evaluate_model` logs."""
    from models.retinanet_tree_groups import pipeline

    logged: list[dict[str, Any]] = []
    monkeypatch.setattr(pipeline, "log_metric_intervals", logged.append)
    return logged


@pytest.fixture()
def fine_tuned_stub(monkeypatch: pytest.MonkeyPatch, stub_run_fn: StubNetwork) -> list[Any]:
    """The fine-tuned model (built from the checkpoint's bytes) is the stand-in that finds every label; the base model
    (built from its file) stays the random one. Holds what each model was built from."""
    import fair_trees.train

    class StubModel:
        def eval(self) -> "StubModel":
            return self

    stub_model = StubModel()
    real_build_model, real_run_fn = fair_trees.train.build_model, fair_trees.train.torch_run_fn
    built_from: list[Any] = []

    def build_model(weights: Any, **kwargs: Any) -> Any:
        built_from.append(weights)
        return stub_model if isinstance(weights, bytes) else real_build_model(weights, **kwargs)

    def torch_run_fn(model: Any, device: Any) -> Any:
        return stub_run_fn if model is stub_model else real_run_fn(model, device)

    monkeypatch.setattr("fair_trees.train.build_model", build_model)
    monkeypatch.setattr("fair_trees.train.torch_run_fn", torch_run_fn)
    return built_from


def test_evaluate_model(
    toy_chips: Path, toy_labels: Path, random_checkpoint: bytes, base_weights: str, split_info: dict[str, Any]
) -> None:
    metrics = _evaluate(toy_chips, toy_labels, split_info, base_weights, random_checkpoint)

    assert set(metrics) == METRIC_KEYS
    for key, value in metrics.items():
        if key in COUNT_KEYS:
            assert type(value) is int, key
        else:
            assert type(value) is float and 0.0 <= value <= 1.0, key
    # Scored on the test chips only.
    assert metrics["test_trees"] == TREES_PER_CHIP * split_info["test_count"]
    assert metrics["test_tree_groups"] == GROUPS_PER_CHIP * split_info["test_count"]


def test_evaluate_model_scores_each_class_against_its_own_labels(
    toy_chips: Path,
    toy_labels: Path,
    random_checkpoint: bytes,
    base_weights: str,
    split_info: dict[str, Any],
    fine_tuned_stub: list[Any],
) -> None:
    metrics = _evaluate(toy_chips, toy_labels, split_info, base_weights, random_checkpoint)

    # Every labelled tree is found, and the extra tree lies in a labelled group, where boxes are not scored.
    assert (metrics["precision_tree"], metrics["recall_tree"], metrics["f1_tree"]) == (1.0, 1.0, 1.0)
    # The point score leaves nothing out: that extra tree claims no point.
    assert (metrics["point_precision_tree"], metrics["point_recall_tree"]) == (0.75, 1.0)
    assert metrics["point_f1_tree"] == round(6 / 7, 4)
    # Every labelled group is found, next to one false group per chip.
    assert (metrics["precision_tree_group"], metrics["recall_tree_group"]) == (0.5, 1.0)
    assert metrics["f1_tree_group"] == round(2 / 3, 4)


def test_evaluate_model_scores_boxes_on_sized_labels_and_points_on_the_original(
    toy_chips: Path,
    toy_labels: Path,
    random_checkpoint: bytes,
    base_weights: str,
    split_info: dict[str, Any],
    baseline: list[dict[str, Any]],
    fine_tuned_stub: list[Any],
) -> None:
    collection = json.loads((toy_labels / "labels.geojson").read_text())
    # The sized labels keep one tree per chip; the ignore zones are the groups.
    trees = [f for f in collection["features"] if f["properties"]["tags"]["natural"] == "tree"]
    groups = [f for f in collection["features"] if f["properties"]["tags"]["natural"] == "tree_group"]
    point_crowns = {
        "labels": {"type": "FeatureCollection", "features": trees[::TREES_PER_CHIP]},
        "ignore": {"type": "FeatureCollection", "features": groups},
        "stats": {},
    }

    metrics = _evaluate(toy_chips, toy_labels, split_info, base_weights, random_checkpoint, point_crowns=point_crowns)

    # One labelled box per test chip, for the fine-tuned model and the base alike, and the extra tree is ignored.
    assert metrics["test_trees"] == baseline[0]["test_trees"] == split_info["test_count"]
    assert (metrics["precision_tree"], metrics["recall_tree"]) == (round(1 / 3, 4), 1.0)
    # All three original points, and no ignore zone.
    assert (metrics["point_precision_tree"], metrics["point_recall_tree"]) == (0.75, 1.0)


def test_evaluate_model_without_tree_labels_scores_trees_zero(
    toy_chips: Path,
    toy_labels: Path,
    random_checkpoint: bytes,
    base_weights: str,
    split_info: dict[str, Any],
    intervals: list[dict[str, Any]],
    fine_tuned_stub: list[Any],
    tmp_path: Path,
) -> None:
    collection = json.loads((toy_labels / "labels.geojson").read_text())
    collection["features"] = [f for f in collection["features"] if f["properties"]["tags"]["natural"] == "tree_group"]
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps(collection))

    metrics = _evaluate(toy_chips, labels, split_info, base_weights, random_checkpoint)

    assert set(metrics) == METRIC_KEYS
    assert {metrics[key] for key in METRIC_KEYS if key.endswith("_tree") or key == "test_trees"} == {0}
    assert metrics["recall_tree_group"] == 1.0
    # The groups keep their intervals.
    assert set(intervals[0]["metrics"]) == {"precision_tree_group", "recall_tree_group", "f1_tree_group"}


def test_evaluate_model_logs_baseline(
    toy_chips: Path,
    toy_labels: Path,
    base_weights: str,
    random_checkpoint: bytes,
    split_info: dict[str, Any],
    baseline: list[dict[str, Any]],
    fine_tuned_stub: list[Any],
) -> None:
    metrics = _evaluate(toy_chips, toy_labels, split_info, base_weights, random_checkpoint)

    assert fine_tuned_stub == [random_checkpoint, Path(base_weights)]
    [base] = baseline
    assert base.keys() == metrics.keys() == METRIC_KEYS
    # Scored on the same test chips: the same label counts.
    assert {key: base[key] for key in COUNT_KEYS} == {key: metrics[key] for key in COUNT_KEYS}
    # The base model's own scores, not the fine-tuned model's: the random model scores below the threshold.
    assert metrics["recall_tree"] == metrics["point_recall_tree"] == 1.0
    assert base["recall_tree"] == base["point_recall_tree"] == 0.0


def test_evaluate_model_scores_each_model_at_its_own_threshold(
    toy_chips: Path,
    toy_labels: Path,
    base_weights: str,
    random_checkpoint: bytes,
    split_info: dict[str, Any],
    baseline: list[dict[str, Any]],
    stub_network: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The same network for both models: only the threshold can part their scores.
    network = stub_network(test={"tree": 0.3, "group": 0.3})
    monkeypatch.setattr("fair_trees.train.torch_run_fn", lambda model, device: network)

    metrics = _evaluate(
        toy_chips, toy_labels, split_info, base_weights, random_checkpoint, params={"confidence_threshold": 0.4}
    )

    assert (metrics["recall_tree"], metrics["recall_tree_group"], metrics["point_recall_tree"]) == (0.0, 0.0, 0.0)
    [base] = baseline
    assert (base["recall_tree"], base["recall_tree_group"], base["point_recall_tree"]) == (1.0, 1.0, 1.0)


@pytest.mark.parametrize("groups", [1, 2])
def test_evaluate_model_logs_intervals(
    groups: int,
    toy_chips: Path,
    toy_labels: Path,
    base_weights: str,
    random_checkpoint: bytes,
    split_info: dict[str, Any],
    intervals: list[dict[str, Any]],
    fine_tuned_stub: list[Any],
) -> None:
    info = {**split_info, "test_chip_names": split_info["test_chip_names"][:groups]}

    metrics = _evaluate(toy_chips, toy_labels, info, base_weights, random_checkpoint)

    [logged] = intervals
    assert (logged["blocks"], logged["groups"], logged["block_size"]) == (groups, groups, 2)
    # One group of blocks says nothing about the spread. Two equal ones have none.
    scored = METRIC_KEYS - COUNT_KEYS if groups == 2 else set()
    assert logged["metrics"] == {key: [metrics[key], metrics[key]] for key in scored}
    assert logged["change"].keys() == scored


def _tune(
    network: Any,
    monkeypatch: pytest.MonkeyPatch,
    toy_chips: Path,
    labels: Path,
    split_info: dict[str, Any],
    point_crowns: dict[str, Any] | None = None,
) -> float:
    from models.retinanet_tree_groups.pipeline import tune_postprocess

    monkeypatch.setattr("fair_trees.train.build_model", lambda *_, **__: torch.nn.Identity())
    monkeypatch.setattr("fair_trees.train.torch_run_fn", lambda model, device: network)
    params = tune_postprocess.entrypoint(
        trained_model=b"",
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(labels),
        split_info=split_info,
        point_crowns=point_crowns,
    )
    assert params.keys() == {"confidence_threshold"}
    # What promotion checks before it makes the value the local model's default.
    assert validate_hyperparameters(params, pystac.Item.from_dict(ITEM)) == []
    return params["confidence_threshold"]


FAINT = {"tree": 0.16, "group": 0.16}  # labelled objects that the default threshold hides
NONE_FOUND = dict.fromkeys(STUB_SCORES, 0.01)


@pytest.mark.parametrize(
    ("train", "val", "expected"),
    [
        # 0.05 to 0.15 all find everything; the nearest to the default is returned.
        pytest.param(FAINT, FAINT, 0.15, id="both-prefer-lower"),
        pytest.param({"false_group": 0.3}, {"false_group": 0.3}, 0.3, id="both-prefer-higher"),
        # On val the lower threshold only lets the false group in.
        pytest.param(FAINT, {"false_group": 0.16}, DEFAULT_THRESHOLD, id="val-disagrees"),
        pytest.param(FAINT, {}, DEFAULT_THRESHOLD, id="val-is-level"),
        pytest.param(NONE_FOUND, NONE_FOUND, DEFAULT_THRESHOLD, id="nothing-found"),
    ],
)
def test_tune_postprocess_keeps_a_threshold_that_val_confirms(
    train: dict[str, float],
    val: dict[str, float],
    expected: float,
    toy_chips: Path,
    toy_labels: Path,
    split_info: dict[str, Any],
    stub_network: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network = stub_network(train=train, val=val)

    assert _tune(network, monkeypatch, toy_chips, toy_labels, split_info) == expected


def test_tune_postprocess_predicts_each_class_once(
    toy_chips: Path,
    toy_labels: Path,
    tree_labels: Path,
    split_info: dict[str, Any],
    stub_network: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chips = split_info["train_count"] + split_info["val_count"]
    both, trees = (stub_network(train=FAINT, val=FAINT) for _ in range(2))
    _tune(both, monkeypatch, toy_chips, toy_labels, split_info)
    _tune(trees, monkeypatch, toy_chips, tree_labels, split_info)

    # One window per chip and labelled class, however many thresholds are tried.
    assert (both.calls, trees.calls) == (2 * chips, chips)


def test_tune_postprocess_fits_sized_trees_on_the_original_points(
    toy_chips: Path,
    toy_labels: Path,
    tree_labels: Path,
    split_info: dict[str, Any],
    stub_network: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    features = json.loads((toy_labels / "labels.geojson").read_text())["features"]
    groups = [f for f in features if f["properties"]["tags"]["natural"] == "tree_group"]
    point_crowns = {
        "labels": json.loads(tree_labels.read_text()),
        "ignore": {"type": "FeatureCollection", "features": groups},
        "stats": {},
    }
    network = stub_network(train={"in_group": 0.21}, val={"in_group": 0.21})

    # Against the sized boxes the extra tree lies in an ignore zone and any threshold is right. It claims no point.
    assert _tune(network, monkeypatch, toy_chips, tree_labels, split_info, point_crowns) == 0.225


def test_tune_postprocess_on_labels_of_tree_groups_only(
    toy_chips: Path,
    toy_labels: Path,
    split_info: dict[str, Any],
    stub_network: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    collection = json.loads((toy_labels / "labels.geojson").read_text())
    collection["features"] = [f for f in collection["features"] if f["properties"]["tags"]["natural"] == "tree_group"]
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps(collection))
    network = stub_network(train={"false_group": 0.3}, val={"false_group": 0.3})

    assert _tune(network, monkeypatch, toy_chips, labels, split_info) == 0.3


def test_tune_postprocess_keeps_the_default_without_val_labels(
    toy_chips: Path,
    toy_labels: Path,
    split_info: dict[str, Any],
    stub_network: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import rasterio
    from rasterio.warp import transform_bounds
    from shapely.geometry import box, shape

    val_areas = []
    for name in split_info["val_chip_names"]:
        with rasterio.open(toy_chips / name) as chip:
            val_areas.append(box(*transform_bounds(chip.crs, "EPSG:4326", *chip.bounds)))
    collection = json.loads((toy_labels / "labels.geojson").read_text())
    kept = [
        f for f in collection["features"] if not any(shape(f["geometry"]).centroid.within(area) for area in val_areas)
    ]
    assert len(kept) < len(collection["features"])
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps(collection | {"features": kept}))

    # With val labels these scores move the threshold to 0.15.
    assert _tune(stub_network(train=FAINT, val=FAINT), monkeypatch, toy_chips, labels, split_info) == DEFAULT_THRESHOLD


def test_tuned_thresholds_hold_the_default() -> None:
    from models.retinanet_tree_groups.pipeline import TUNED_THRESHOLDS

    assert DEFAULT_THRESHOLD in TUNED_THRESHOLDS
    assert (min(TUNED_THRESHOLDS), max(TUNED_THRESHOLDS)) == (0.05, 0.5)


def test_training_pipeline_scores_the_base_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    from models.retinanet_tree_groups import pipeline

    calls: dict[str, dict[str, Any]] = {}

    def record(name: str, outputs: Any) -> Any:
        def step(**kwargs: Any) -> Any:
            calls[name] = kwargs
            return outputs

        return step

    monkeypatch.setattr(pipeline, "split_dataset", record("split_dataset", "split"))
    monkeypatch.setattr(pipeline, "train_model", record("train_model", ("model", "crowns")))
    monkeypatch.setattr(pipeline, "tune_postprocess", record("tune_postprocess", "tuned"))
    monkeypatch.setattr(pipeline, "evaluate_model", record("evaluate_model", "metrics"))
    monkeypatch.setattr(pipeline, "export_onnx", record("export_onnx", "onnx"))
    pipeline.training_pipeline.entrypoint(
        base_model_weights="base.pt",
        dataset_chips={"image": "chips"},
        dataset_labels="labels",
        num_classes=2,
        hyperparameters={},
    )

    assert calls["evaluate_model"]["base_model_weights"] == "base.pt"
    assert calls["evaluate_model"]["trained_model"] == "model"
    assert calls["evaluate_model"]["split_info"] == "split"
    assert calls["evaluate_model"]["point_crowns"] == calls["tune_postprocess"]["point_crowns"] == "crowns"
    assert calls["tune_postprocess"]["trained_model"] == "model"
    assert calls["evaluate_model"]["recommended_inference_params"] == "tuned"
    assert calls["export_onnx"]["recommended_inference_params"] == "tuned"


def test_export_onnx(random_checkpoint: bytes, base_hyperparameters: dict[str, Any]) -> None:
    import onnx
    import onnxruntime as ort

    from models.retinanet_tree_groups.pipeline import export_onnx

    onnx_bytes = export_onnx.entrypoint(
        trained_model=random_checkpoint,
        hyperparameters=base_hyperparameters,
        recommended_inference_params={"confidence_threshold": 0.3},
    )

    assert isinstance(onnx_bytes, bytes)
    proto = onnx.load_from_string(onnx_bytes)
    onnx.checker.check_model(proto)
    metadata = {entry.key: json.loads(entry.value) for entry in proto.metadata_props}
    # fAIr sends the threshold of the model's item; the file agrees with it for anyone who uses the file alone.
    assert metadata[THRESHOLDS_KEY] == {"tree": 0.3, "tree_group": 0.3}
    assert metadata[WINDOWS_KEY] == BASE_WINDOWS

    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    declared = [output["name"] for output in ITEM["properties"]["mlm:output"][:3]]
    assert [output.name for output in session.get_outputs()] == declared
    outputs = session.run(declared, {"image": np.zeros((2, 3, 130, 160), np.float32)})
    boxes, scores, labels = (np.asarray(output) for output in outputs)
    assert scores.shape == labels.shape and boxes.shape == (*scores.shape, 4) and len(boxes) == 2
    assert set(np.unique(labels)) == {1, 2} and scores.min() >= 0 and scores.max() <= 1
    assert boxes.min() >= 0 and boxes[..., [0, 2]].max() <= 160 and boxes[..., [1, 3]].max() <= 130


def test_scoring_settings_are_the_items_inference_defaults() -> None:
    from models.retinanet_tree_groups import pipeline

    defaults = ITEM["properties"]["mlm:hyperparameters"]
    # Field by field, what evaluate_model scores the base model with, and validation but for the threshold.
    params = pipeline._serving_params()
    assert params.confidence_threshold == defaults["inference.confidence_threshold"]
    assert params.window_overlap == defaults["inference.window_overlap"]
    assert params.edge_band == defaults["inference.edge_band"]
    assert params.group_merge == "overlap"
    assert {"window_m": params.window_m, "group_window_m": params.group_window_m} == BASE_WINDOWS


def test_inference_defaults_match_item() -> None:
    from models.retinanet_tree_groups.predict import INFERENCE_DEFAULTS, USER_INFERENCE_KEYS

    defaults = ITEM["properties"]["mlm:hyperparameters"]
    spec = {entry["key"]: entry for entry in ITEM["properties"]["fair:hyperparameters_spec"]}
    for key in USER_INFERENCE_KEYS:
        assert defaults[f"inference.{key}"] == spec[key]["default"] == INFERENCE_DEFAULTS[key], key
    # The caller's inference keys are exactly the item's; group_merge is the pack's, not the caller's.
    assert {key for key in defaults if key.startswith("inference.")} == {f"inference.{k}" for k in USER_INFERENCE_KEYS}


def test_window_overlap_range_is_inside_the_librarys() -> None:
    spec = {entry["key"]: entry for entry in ITEM["properties"]["fair:hyperparameters_spec"]}

    assert 0 <= spec["window_overlap"]["min"] < spec["window_overlap"]["max"] <= MAX_WINDOW_OVERLAP


def test_predict_ignores_undeclared_keys(library_calls: list[tuple[Path, dict[str, Any]]], toy_chips: Path) -> None:
    from models.retinanet_tree_groups.predict import INFERENCE_DEFAULTS, predict

    predict(None, {"image": str(toy_chips)}, {"group_merge": "join", "iou_threshold": 0.9, "edge_band": 0.03})

    assert library_calls == [(toy_chips, {**INFERENCE_DEFAULTS, "edge_band": 0.03})]


def test_split_defaults_match_item(toy_chips: Path, toy_labels: Path) -> None:
    spec, defaults = ITEM["properties"]["fair:split_spec"], ITEM["properties"]["mlm:hyperparameters"]

    info = _split(toy_chips, toy_labels, {})
    assert info["val_ratio"] == spec["default_ratio"] == defaults["training.val_ratio"]
    assert info == _split(toy_chips, toy_labels, {"split_seed": spec["seed"]})


def test_run_inference(
    toy_chips: Path,
    onnx_model: Path,
    generate_toy_dataset: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from models.retinanet_tree_groups.pipeline import run_inference

    # load_session copies the model into a temp dir it never removes; keep that copy under tmp_path.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    result = run_inference.entrypoint(
        model_uri=str(onnx_model), input_images={"image": str(toy_chips)}, inference_params=EVERY_BOX
    )

    assert validate_predictions_geojson(result, pystac.Item.from_dict(ITEM)) == []
    features = result["features"]
    assert {f["properties"]["class"] for f in features} == {1, 2}
    for feature in features:
        props = feature["properties"]
        assert props.keys() == {"class", "confidence", "in_group"}
        assert type(props["class"]) is int
        assert type(props["confidence"]) is float and 0.0 <= props["confidence"] <= 1.0
        assert type(props["in_group"]) is (bool if props["class"] == 1 else type(None))
    # Longitude first, inside the toy chips; boxes clipped to a chip edge may differ from it in the last float digit.
    west, south, east, north = json.loads(generate_toy_dataset["dataset_stac_item"].read_text())["bbox"]
    margin = 1e-9  # degrees, about 0.1 mm
    for lon, lat in (point for f in features for point in f["geometry"]["coordinates"][0]):
        assert type(lon) is float and type(lat) is float
        assert west - margin <= lon <= east + margin and south - margin <= lat <= north + margin


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts) -> None:
    from models.retinanet_tree_groups import pipeline

    # 20 x 20 tiles in blocks of 16 at a stride of 12: two blocks a side, the second holding the last 8 tiles.
    assert block_tile_counts(pipeline, "image") == [256, 128, 128, 64]


def test_run_inference_refuses_mixed_zooms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from models.retinanet_tree_groups.pipeline import run_inference

    for zoom in (19, 20):
        (tmp_path / f"OAM-1-1-{zoom}.tif").write_bytes(b"")
    monkeypatch.setattr("fair.serve.base.load_session", lambda _uri: None)

    with pytest.raises(ValueError, match=r"Tiles must share one zoom, got \[19, 20\]"):
        run_inference.entrypoint("model.onnx", {"image": str(tmp_path)}, {})


def test_predict_keeps_a_threshold_of_zero_for_both_classes(session: Any, one_chip: Path) -> None:
    from models.retinanet_tree_groups.pipeline import predict

    result = predict(session, {"image": str(one_chip)}, EVERY_BOX)

    assert {f["properties"]["class"] for f in result["features"]} == {1, 2}


def test_predict_keeps_only_features_centred_in_the_bbox(session: Any, one_chip: Path) -> None:
    from models.retinanet_tree_groups.pipeline import predict

    # The west half of the chip, as fair.serve.base sends it: [west, south, east, north] in EPSG:4326.
    west, south, east, north = tile_bounds_4326(*parse_oam_name(next(one_chip.glob("*.tif")).name))
    bbox = [west, south, (west + east) / 2, north]
    everything = predict(session, {"image": str(one_chip)}, EVERY_BOX)["features"]
    inside = predict(session, {"image": str(one_chip)}, EVERY_BOX, bbox=bbox)["features"]

    assert 0 < len(inside) < len(everything)
    for feature in inside:
        ring = feature["geometry"]["coordinates"][0]
        lon, lat = (ring[0][0] + ring[2][0]) / 2, (ring[0][1] + ring[2][1]) / 2
        assert bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]


def test_predict_marks_the_trees_inside_a_predicted_group(stub_run_fn: Any, one_chip: Path) -> None:
    from models.retinanet_tree_groups.pipeline import predict

    features = predict(_StubSession(stub_run_fn), {"image": str(one_chip)}, {})["features"]

    trees = [f for f in features if f["properties"]["class"] == 1]
    groups = [f for f in features if f["properties"]["class"] == 2]
    assert len(trees) == TREES_PER_CHIP + 1 and len(groups) == GROUPS_PER_CHIP + 1
    assert all(f["properties"]["in_group"] is None for f in groups)
    [inside] = [f for f in trees if f["properties"]["in_group"] is True]
    assert sum(f["properties"]["in_group"] is False for f in trees) == TREES_PER_CHIP

    def centre(feature: dict[str, Any]) -> tuple[float, float]:
        ring = feature["geometry"]["coordinates"][0]
        return (ring[0][0] + ring[2][0]) / 2, (ring[0][1] + ring[2][1]) / 2

    lon, lat = centre(inside)
    assert any(
        min(p[0] for p in ring) < lon < max(p[0] for p in ring)
        and min(p[1] for p in ring) < lat < max(p[1] for p in ring)
        for ring in (g["geometry"]["coordinates"][0] for g in groups)
    )


def test_predict_serves_the_items_threshold_not_the_models(session: Any, one_chip: Path) -> None:
    from models.retinanet_tree_groups.pipeline import predict

    # The model's own thresholds (0) would keep every box.
    assert predict(session, {"image": str(one_chip)}, {})["features"] == []


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        pytest.param({}, {}, id="nothing"),
        pytest.param({"confidence_threshold": None}, {}, id="none"),
        pytest.param({"window_overlap": ""}, {}, id="empty"),
        pytest.param({"confidence_threshold": 0.0}, {"confidence_threshold": 0.0}, id="zero"),
        pytest.param(
            {"confidence_threshold": 0.3, "window_overlap": 0.4, "edge_band": 0.04},
            {"confidence_threshold": 0.3, "window_overlap": 0.4, "edge_band": 0.04},
            id="all",
        ),
        pytest.param(SMOKE_TEST_PARAMS, {"confidence_threshold": 0.5}, id="smoke-test"),
    ],
)
def test_predict_fills_the_items_defaults(
    params: dict[str, Any],
    expected: dict[str, Any],
    library_calls: list[tuple[Path, dict[str, Any]]],
    toy_chips: Path,
) -> None:
    from models.retinanet_tree_groups.predict import INFERENCE_DEFAULTS, predict

    predict(None, {"image": str(toy_chips)}, params)

    # No window sizes: the library takes them from the model.
    assert library_calls == [(toy_chips, {**INFERENCE_DEFAULTS, **expected})]


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({"window_overlap": 0.0, "confidence_threshold": 1.0}, id="low-and-high-ends"),
        pytest.param({"window_overlap": 0.4, "confidence_threshold": 0}, id="high-and-low-ends"),
        pytest.param({"edge_band": 0.0}, id="no-edge-band"),
    ],
)
def test_predict_keeps_values_inside_the_items_ranges(
    params: dict[str, Any], library_calls: list[tuple[Path, dict[str, Any]]], toy_chips: Path
) -> None:
    from models.retinanet_tree_groups.pipeline import predict

    predict(None, {"image": str(toy_chips)}, params)

    [(_, sent)] = library_calls
    assert {key: sent[key] for key in params} == params


def test_bad_overlap_raises_in_library(toy_chips: Path) -> None:
    from models.retinanet_tree_groups.pipeline import predict

    # Above the library's cap (its message, not a pack check): many more window passes for a live request.
    with pytest.raises(ValueError, match=r"window_overlap must satisfy 0 <= window_overlap <= 0\.5, got 0\.6"):
        predict(None, {"image": str(toy_chips)}, {"window_overlap": 0.6})


def test_predict_drops_parameters_the_item_does_not_declare(
    library_calls: list[tuple[Path, dict[str, Any]]], toy_chips: Path
) -> None:
    from models.retinanet_tree_groups import pipeline

    pipeline.predict(None, {"image": str(toy_chips)}, {**SMOKE_TEST_PARAMS, "group_merge": "join"})

    [(_, sent)] = library_calls
    # Served at the decode settings the metrics were scored at (the model's windows are 60 m and 120 m).
    served = replace(parse_inference_params(sent), **BASE_WINDOWS)
    assert served == replace(pipeline._serving_params(), confidence_threshold=SMOKE_TEST_PARAMS["confidence_threshold"])


def test_preprocess_gives_the_network_input_of_one_window(session: Any, one_chip: Path) -> None:
    from models.retinanet_tree_groups.pipeline import preprocess

    batch = preprocess(next(one_chip.glob("*.tif")))

    # A 256 px chip, resized to 800 px on its short side and not normalised: the graph does that.
    assert batch.dtype == np.float32 and batch.shape == (1, 3, 800, 800)
    assert batch.min() >= 0 and batch.max() <= 1
    boxes = session.run(["boxes"], {"image": batch})[0]
    assert boxes.shape[0] == 1 and boxes.shape[2] == 4


_SERVE_WITHOUT_TORCH = """
import json
import sys
from pathlib import Path

# Training-only packages the inference image does not hold: importing one now raises ImportError.
sys.modules["torch"] = sys.modules["torchvision"] = sys.modules["onnx"] = None

from fair.serve.base import load_session
from models.retinanet_tree_groups.predict import predict, preprocess

model, chips = sys.argv[1:]
batch = preprocess(next(Path(chips).glob("*.tif")))
result = predict(load_session(model), {"image": chips}, {"confidence_threshold": 0.0})
print(json.dumps({"features": len(result["features"]), "shape": list(batch.shape)}))
"""


def test_serving_runs_without_torch(onnx_model: Path, one_chip: Path, tmp_path: Path) -> None:
    script = tmp_path / "serve_without_torch.py"
    script.write_text(_SERVE_WITHOUT_TORCH)

    # A fresh interpreter: this one has torch loaded already. zenml needs the script as a file.
    run = subprocess.run(
        [sys.executable, str(script), str(onnx_model), str(one_chip)],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "TMPDIR": str(tmp_path)},  # load_session's model copy
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    assert run.returncode == 0, run.stderr[-3000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out["features"] > 0 and out["shape"] == [1, 3, 800, 800]


def test_predict_module_imports_no_training_stack() -> None:
    check = (
        "import models.retinanet_tree_groups.predict, sys; "
        "assert not any(m.split('.')[0] in {'zenml','mlflow'} or m.startswith(('fair.zenml','fair.client')) "
        "for m in sys.modules)"
    )

    # Live serving imports predict.py from an image without them. fair's .pth patch imports zenml at interpreter
    # start unless told not to.
    run = subprocess.run(
        [sys.executable, "-c", check],
        cwd=REPO_ROOT,
        env={**os.environ, "FAIR_SKIP_ZENML_PATCH": "1"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert run.returncode == 0, run.stderr[-3000:]


def _toy_dataset_of(generate_toy_dataset: dict[str, Path], geometry: str) -> pystac.Item:
    dataset = json.loads(generate_toy_dataset["dataset_stac_item"].read_text())
    dataset["properties"] |= {"fair:geometry_type": geometry, "keywords": ["tree", "object-detection", geometry]}
    return pystac.Item.from_dict(dataset)


@pytest.mark.parametrize("geometry", ["point", "polygon"])
def test_a_dataset_of_tree_points_or_polygons_fits_the_model(
    generate_toy_dataset: dict[str, Path], geometry: str
) -> None:
    from fair.stac.validators import validate_compatibility

    dataset = _toy_dataset_of(generate_toy_dataset, geometry)

    assert validate_compatibility(pystac.Item.from_dict(ITEM), dataset) == []


def test_a_dataset_of_lines_does_not_fit_the_model(generate_toy_dataset: dict[str, Path]) -> None:
    from fair.stac.validators import validate_compatibility

    errors = validate_compatibility(pystac.Item.from_dict(ITEM), _toy_dataset_of(generate_toy_dataset, "line"))

    assert any("Geometry type mismatch" in error for error in errors)


def _box_feature(class_value: int, in_group: Any) -> dict[str, Any]:
    ring = [[0.0, 0.0], [0.0, 0.001], [0.001, 0.001], [0.001, 0.0], [0.0, 0.0]]
    properties = {"class": class_value, "confidence": 0.5, "in_group": in_group}
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": properties}


def _predictions(*features: dict[str, Any]) -> dict[str, Any]:
    return {"type": "FeatureCollection", "features": list(features)}


def test_in_group_null_passes_validator() -> None:
    item = pystac.Item.from_dict(ITEM)
    ok = _predictions(_box_feature(2, None), _box_feature(1, True), _box_feature(1, False))
    bad = _predictions(_box_feature(1, "yes"))

    assert validate_predictions_geojson(ok, item) == []
    assert validate_predictions_geojson(bad, item) != []
