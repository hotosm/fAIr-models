"""Shared pytest fixtures for model pipeline tests.

Per-model conftest provides a generate_toy_dataset fixture that creates chips,
labels, and a dataset STAC item in a tmp directory. Mocks ZenML/MLflow
instrumentation so step tests run without a live server.
"""

from __future__ import annotations

import contextlib
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--model-dir", type=str, help="Path to model directory under models/")


@pytest.fixture(scope="session")
def model_dir(request: pytest.FixtureRequest) -> Path:
    raw = request.config.getoption("--model-dir", default=None)
    if raw:
        return Path(raw).resolve()
    for arg in request.config.args:
        candidate = Path(arg).resolve()
        for parent in [candidate, *candidate.parents]:
            if (parent / "stac-item.json").exists() and (parent / "pipeline.py").exists():
                return parent
    msg = "Cannot determine model directory. Pass --model-dir or run from models/<name>/tests/"
    raise pytest.UsageError(msg)


@pytest.fixture(scope="session")
def toy_chips(generate_toy_dataset: dict[str, Path]) -> Path:
    return generate_toy_dataset["chips"]


@pytest.fixture(scope="session")
def toy_labels(generate_toy_dataset: dict[str, Path]) -> Path:
    return generate_toy_dataset["labels"]


@pytest.fixture()
def base_hyperparameters() -> dict[str, Any]:
    return {"epochs": 1}


@contextmanager
def _noop_context(*_args: Any, **_kwargs: Any):
    yield


def _discover_pipeline_modules() -> list[str]:
    models_root = Path(__file__).parent
    return sorted(f"models.{p.parent.name}.pipeline" for p in models_root.glob("*/pipeline.py"))


@pytest.fixture(autouse=True)
def mock_instrumentation(request: pytest.FixtureRequest):
    # Promotion reads real ZenML metrics in the shared end-to-end test.
    if request.node.get_closest_marker("slow") is not None:
        yield
        return

    import importlib

    patches = [
        patch("fair.zenml.instrumentation.mlflow_training_context", _noop_context),
        patch("fair.zenml.instrumentation.log_evaluation_results"),
        patch("fair.zenml.metrics.log_metadata"),
        patch("fair.zenml.metrics.log_loss_history"),
        patch("mlflow.log_metric"),
        patch("zenml.log_metadata"),
    ]
    for module_name in _discover_pipeline_modules():
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        # Prediction-only modules import none of the training instrumentation.
        if hasattr(module, "log_metadata"):
            patches.append(patch(f"{module_name}.log_metadata"))
        if hasattr(module, "mlflow_training_context"):
            patches.append(patch(f"{module_name}.mlflow_training_context", _noop_context))
        if hasattr(module, "log_evaluation_results"):
            patches.append(patch(f"{module_name}.log_evaluation_results"))

    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        yield


@pytest.fixture(scope="session", autouse=True)
def _force_cpu():
    os.environ["FAIR_FORCE_CPU"] = "1"


@pytest.fixture()
def block_tile_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Tile count of each `predict` call when a pipeline's `run_inference` runs over 20 x 20 empty OAM tiles."""

    def run(pipeline: Any, input_name: str) -> list[int]:
        for x in range(20):
            for y in range(20):
                (tmp_path / f"OAM-{x}-{y}-19.tif").write_bytes(b"")
        counts: list[int] = []

        def record(_session: Any, images: dict[str, str], _params: dict[str, Any]) -> dict[str, Any]:
            counts.append(len(list(Path(images[input_name]).iterdir())))
            return {"type": "FeatureCollection", "features": []}

        monkeypatch.setattr("fair.serve.base.load_session", lambda _uri: None)
        monkeypatch.setattr(pipeline, "predict", record)
        pipeline.run_inference.entrypoint("model.onnx", {input_name: str(tmp_path)}, {})
        return counts

    return run
