from __future__ import annotations

import sys
from types import ModuleType

import pystac
import yaml

import fair.serve.base as serve_base
import fair.utils.data as data_utils
from fair.client import FairClient
from fair.stac.constants import BASE_MODELS_COLLECTION
from fair.zenml import steps
from tests.test_client_knative_coverage import DummyBackend, _build_base_model_item


def _prediction_only_item(entrypoint: str) -> pystac.Item:
    item = _build_base_model_item("prediction-only")
    del item.assets["checkpoint"]
    del item.assets["mlm:training"]
    item.assets["source-code"].extra_fields["mlm:entrypoint"] = entrypoint
    item.add_asset(
        "batch-inference",
        pystac.Asset(href="ghcr.io/example/model@sha256:abc", media_type="application/vnd.oci.image.index.v1+json"),
    )
    return item


def _prepare(monkeypatch, tmp_path, item: pystac.Item):
    client = FairClient(stac_api_url="https://stac.example.com", dsn="postgresql://example", config_dir=str(tmp_path))
    monkeypatch.setattr(client, "_get_backend", lambda: DummyBackend({(BASE_MODELS_COLLECTION, item.id): item}))
    monkeypatch.setattr(client, "_artifact_store_prefix", lambda: "")
    module, config = client._prepare_inference_pipeline(local_model_id=item.id, input_images={"image": "s3://b/chips"})
    return module, yaml.safe_load(config.read_text())["parameters"]


def test_external_entrypoint_runs_the_generic_pipeline(monkeypatch, tmp_path) -> None:
    module, parameters = _prepare(monkeypatch, tmp_path, _prediction_only_item("author_models.trees:predict"))

    assert module is steps
    assert parameters["entrypoint"] == "author_models.trees:predict"


def test_bundled_entrypoint_keeps_its_own_pipeline(monkeypatch, tmp_path) -> None:
    bundled = ModuleType("models.bundled.pipeline")
    monkeypatch.setitem(sys.modules, "models.bundled.pipeline", bundled)

    module, parameters = _prepare(monkeypatch, tmp_path, _prediction_only_item("models.bundled.pipeline:predict"))

    assert module is bundled
    assert "entrypoint" not in parameters


def test_generic_step_calls_the_entrypoint_with_local_chips(monkeypatch, tmp_path) -> None:
    calls = []
    author = ModuleType("author_models")
    monkeypatch.setattr(
        author,
        "predict",
        lambda session, chips, params: calls.append((session, chips, params)) or {"features": []},
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "author_models", author)
    monkeypatch.setattr(serve_base, "load_session", lambda uri: f"session:{uri}")
    (tmp_path / "OAM-1-1-19.tif").write_bytes(b"")
    monkeypatch.setattr(data_utils, "resolve_directory", lambda href: tmp_path if href == "s3://b/chips" else None)

    result = steps.run_inference.entrypoint(
        "s3://b/model.onnx", {"image": "s3://b/chips"}, {"t": 0.5}, "author_models:predict"
    )

    assert result == {"features": []}
    assert calls == [("session:s3://b/model.onnx", {"image": str(tmp_path)}, {"t": 0.5})]
