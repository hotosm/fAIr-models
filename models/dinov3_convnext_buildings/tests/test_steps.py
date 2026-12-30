"""Step tests for dinov3-convnext-buildings.

Each test runs the real @step entrypoint on toy z19 chips and GeoJSON labels. The checkpoint is the network with random
weights, built here, so nothing is downloaded (the encoder on the hub is gated). Telemetry sinks (zenml/mlflow) are
no-ops via models/conftest.py.
"""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

METRICS = {"pixel_iou", "instance_precision", "instance_recall", "instance_f1", "panoptic_quality"}
QUICK = {"epochs": 1, "samples_per_epoch": 2, "batch_size": 2, "learning_rate": 1e-2}


@contextmanager
def no_telemetry() -> Iterator[None]:
    """models/conftest.py's mocks, for the session fixtures, which are set up before it runs."""
    pipeline = "models.dinov3_convnext_buildings.pipeline"
    with (
        patch(f"{pipeline}.log_metadata"),
        patch(f"{pipeline}.log_evaluation_results"),
        patch(f"{pipeline}.mlflow_training_context", lambda *_a, **_k: nullcontext()),
        patch("fair.zenml.metrics.log_metadata"),
        patch("mlflow.log_metric"),
    ):
        yield


@pytest.fixture(scope="session")
def pretrained_weights(tmp_path_factory: pytest.TempPathFactory) -> str:
    import torch

    from models.dinov3_convnext_buildings import net

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("weights") / "checkpoint.pt"
    net.save(net.BuildingNet(net.new_convnext(), net.Decoder()), path)
    return str(path)


@pytest.fixture(scope="session")
def split_info(toy_chips: Path, toy_labels: Path) -> dict[str, Any]:
    from models.dinov3_convnext_buildings.pipeline import split_dataset

    with no_telemetry():
        return split_dataset.entrypoint(
            dataset_chips={"image": str(toy_chips)}, dataset_labels=str(toy_labels), hyperparameters={}
        )


@pytest.fixture(scope="session")
def trained(toy_chips: Path, toy_labels: Path, pretrained_weights: str, split_info: dict[str, Any]) -> Any:
    from models.dinov3_convnext_buildings.pipeline import train_model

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
    """Every chip is in at most one split, and chips without OAM names are refused."""
    import shutil

    from models.dinov3_convnext_buildings.pipeline import split_dataset

    names = split_info["train_chip_names"] + split_info["val_chip_names"] + split_info["test_chip_names"]
    assert min(split_info["train_count"], split_info["val_count"], split_info["test_count"]) > 0
    assert len(set(names)) == len(names) and set(names) <= {p.name for p in toy_chips.iterdir()}
    for i, chip in enumerate(sorted(toy_chips.iterdir())):
        shutil.copy(chip, tmp_path / f"chip_{i}.tif")
    with pytest.raises(ValueError, match="x-y-z tile"):
        split_dataset.entrypoint(
            dataset_chips={"image": str(tmp_path)}, dataset_labels=str(toy_labels), hyperparameters={}
        )


def test_train_model(trained: Any, pretrained_weights: str) -> None:
    import torch

    from models.dinov3_convnext_buildings import net

    assert isinstance(trained, net.BuildingNet)
    assert next(trained.parameters()).device.type == "cpu"
    base = net.load(pretrained_weights).state_dict()
    changed = {k for k, v in trained.state_dict().items() if not torch.equal(v, base[k])}
    # the head is kept only if it beats the base model on val, which a random network on toy chips need not do
    assert changed <= {"decoder.head.weight", "decoder.head.bias"}, "only the decoder's output head may train"


def test_trained_model_runs_after_unpickling_in_a_fresh_process(trained: Any, tmp_path: Path) -> None:
    """ZenML pickles the trained model (so it must not carry transformers' unpicklable output-capturing hooks) and the
    next step unpickles it in a new process, where it must still run."""
    import os
    import subprocess
    import sys

    import torch

    path = tmp_path / "model.pt"
    torch.save(trained, path)
    code = (
        "import sys, torch\n"
        "m = torch.load(sys.argv[1], weights_only=False)\n"
        "with torch.no_grad():\n"
        "    assert m(torch.zeros(1, 3, 256, 256)).shape == (1, 4, 256, 256)\n"
    )
    root = Path(__file__).resolve().parents[3]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))}
    result = subprocess.run([sys.executable, "-c", code, str(path)], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]


def test_evaluate_model(
    trained: Any,
    toy_chips: Path,
    toy_labels: Path,
    split_info: dict[str, Any],
    pretrained_weights: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from models.dinov3_convnext_buildings import pipeline

    baseline: list[dict[str, float]] = []
    downloaded: list[str] = []
    download = pipeline._download_checkpoint
    intervals: list[dict[str, Any]] = []
    monkeypatch.setattr(pipeline, "log_baseline_metrics", baseline.append)
    monkeypatch.setattr(pipeline, "log_metric_intervals", intervals.append)
    block_intervals = Mock(wraps=pipeline.block_intervals)
    monkeypatch.setattr(pipeline, "block_intervals", block_intervals)
    monkeypatch.setattr(pipeline, "_download_checkpoint", lambda url: downloaded.append(url) or download(url))
    metrics = pipeline.evaluate_model.entrypoint(
        trained_model=trained,
        dataset_chips={"image": str(toy_chips)},
        dataset_labels=str(toy_labels),
        hyperparameters={},
        split_info=split_info,
        base_model_weights=pretrained_weights,
        num_classes=2,
    )
    assert set(metrics) == METRICS
    assert all(0.0 <= v <= 1.0 for v in metrics.values())
    assert downloaded == [pretrained_weights]
    assert set(baseline[0]) == METRICS
    assert all(0.0 <= v <= 1.0 for v in baseline[0].values())
    # The toy test split is one group of touching blocks, which gives no interval.
    assert (intervals[0]["groups"], intervals[0]["metrics"]) == (1, {})
    assert intervals[0]["block_size"] == split_info["block_size"]
    counts, scores, _ = block_intervals.call_args.args
    base = block_intervals.call_args.kwargs["baseline_counts"]
    assert set(counts) == set(base) == set(split_info["test_chip_names"])
    assert (scores(pipeline.sum_counts(counts)), scores(pipeline.sum_counts(base))) == (metrics, baseline[0])


def test_export_onnx(trained: Any) -> None:
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    from models.dinov3_convnext_buildings.pipeline import export_onnx

    onnx_bytes = export_onnx.entrypoint(trained_model=trained, hyperparameters={}, num_classes=2)
    assert isinstance(onnx_bytes, bytes)
    graph = onnx.load_from_string(onnx_bytes).graph
    assert [i.name for i in graph.input] == ["image"]
    assert [o.name for o in graph.output] == ["maps"]

    x = np.random.default_rng(0).standard_normal((2, 3, 256, 256), dtype=np.float32)
    got = np.asarray(ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"]).run(None, {"image": x})[0])
    with torch.no_grad():
        want = trained.probabilities(torch.from_numpy(x)).numpy()
    assert got.shape == (2, 4, 512, 512)
    assert np.abs(got - want).max() < 1e-3


def test_tune_postprocess(trained: Any, toy_chips: Path, toy_labels: Path, split_info: dict[str, Any]) -> None:
    from models.dinov3_convnext_buildings import post, tune
    from models.dinov3_convnext_buildings.pipeline import tune_postprocess

    def run(n_trials: int) -> dict[str, Any]:
        return tune_postprocess.entrypoint(
            trained_model=trained,
            dataset_chips={"image": str(toy_chips)},
            dataset_labels=str(toy_labels),
            hyperparameters={"tune_postprocess_trials": n_trials},
            split_info=split_info,
        )

    published = {k: getattr(post.Settings(), k) for k in tune.SEARCH}
    assert run(0) == published
    best = run(3)
    assert set(best) == set(tune.SEARCH)
    for key, (lo, hi) in tune.SEARCH.items():
        assert lo <= best[key] <= hi and type(best[key]) is type(published[key])


def test_run_inference_predicts_a_large_area_block_by_block(block_tile_counts) -> None:
    from models.dinov3_convnext_buildings import pipeline

    assert block_tile_counts(pipeline, "image") == [256, 96, 96, 36]
