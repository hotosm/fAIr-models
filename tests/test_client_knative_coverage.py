from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import httpx
import mercantile
import pystac
import pytest
from kubernetes.client.exceptions import ApiException

import fair.client as client_module
import fair.infra.knative as knative_module
from fair.client import FairClient, FairClientError
from fair.stac.catalog_manager import StacCatalogManager
from fair.stac.collections import initialize_catalog
from fair.stac.constants import BASE_MODELS_COLLECTION, DATASETS_COLLECTION, LOCAL_MODELS_COLLECTION, PROJECTION_SCHEMA


class DummyBackend:
    def __init__(self, items: dict[tuple[str, str], pystac.Item] | None = None) -> None:
        self.items = items or {}
        self.published: list[tuple[str, pystac.Item]] = []

    def get_item(self, collection: str, item_id: str) -> pystac.Item:
        key = (collection, item_id)
        if key not in self.items:
            raise KeyError(item_id)
        return self.items[key]

    def publish_item(self, collection: str, item: pystac.Item) -> pystac.Item:
        self.published.append((collection, item))
        return item

    def item_href(self, collection: str, item_id: str) -> str:
        return f"https://example.com/{collection}/{item_id}.json"


class DummyResponse:
    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self._payload = payload or {"status": "ok"}

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


class DummyOutput:
    def __init__(self, value: Any) -> None:
        self._value = value

    def load(self) -> Any:
        return self._value


class DummyPipeline:
    def __init__(self, run: Any) -> None:
        self._run = run
        self.config_path: str | None = None

    def with_options(self, *, config_path: str, enable_cache: bool, settings: Any = None) -> Any:
        self.config_path = config_path

        def _runner() -> Any:
            return self._run

        return _runner


class DummyApiException(ApiException):
    def __init__(self, status: int) -> None:
        super().__init__(status=status)
        self.status = status


class DummyCustomObjectsApi:
    def __init__(self, items: list[dict[str, Any]] | None = None, missing_names: set[str] | None = None) -> None:
        self.items = items or []
        self.missing_names = missing_names or set()
        self.created: list[dict[str, Any]] = []
        self.patched: list[dict[str, Any]] = []
        self.deleted: list[str] = []

    def get_namespaced_custom_object(self, *, name: str, **_: Any) -> dict[str, Any]:
        if name in self.missing_names:
            raise DummyApiException(status=404)
        return {"metadata": {"name": name}}

    def create_namespaced_custom_object(self, *, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.created.append(body)
        return body

    def patch_namespaced_custom_object(self, *, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.patched.append(body)
        return body

    def list_namespaced_custom_object(self, **_: Any) -> dict[str, Any]:
        return {"items": self.items}

    def delete_namespaced_custom_object(self, *, name: str, **_: Any) -> None:
        if name == "missing-service":
            raise DummyApiException(status=404)
        if name == "broken-service":
            raise DummyApiException(status=500)
        self.deleted.append(name)


def _build_item(item_id: str, properties: dict[str, Any] | None = None) -> pystac.Item:
    return pystac.Item(
        id=item_id,
        geometry={
            "type": "Polygon",
            "coordinates": [[[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]],
        },
        bbox=[-180, -90, 180, 90],
        datetime=datetime.now(UTC),
        properties=properties or {},
    )


def _build_base_model_item(item_id: str = "dinov3s-buildings") -> pystac.Item:
    item = _build_item(
        item_id,
        {
            "mlm:name": item_id,
            "mlm:input": [{"name": "image"}],
            "mlm:hyperparameters": {"inference.confidence_threshold": 0.5},
            "version": "1",
        },
    )
    item.add_asset("checkpoint", pystac.Asset(href="https://example.com/checkpoint.pt"))
    item.add_asset("model", pystac.Asset(href="https://example.com/model.onnx"))
    item.add_asset("mlm:inference", pystac.Asset(href="https://example.com/model.onnx"))
    item.add_asset("mlm:training", pystac.Asset(href="https://example.com/training-image"))
    item.add_asset(
        "source-code",
        pystac.Asset(
            href="https://example.com/source.tar.gz",
            extra_fields={"mlm:entrypoint": "models.resnet.pipeline:train"},
        ),
    )
    return item


def _build_dataset_source_item(chips_href: str, labels_href: str) -> pystac.Item:
    item = _build_item(
        "dataset-source",
        {
            "title": "Dataset Source",
            "description": "demo",
            "label:type": "vector",
            "label:tasks": ["segmentation"],
            "label:classes": [{"name": "building"}],
            "keywords": ["demo"],
            "providers": [{"name": "provider"}],
            "license": "CC-BY-4.0",
        },
    )
    item.add_asset("chips", pystac.Asset(href=chips_href))
    item.add_asset("labels", pystac.Asset(href=labels_href))
    item.add_link(pystac.Link(rel="source", target="https://example.com/imagery.tif"))
    return item


def test_client_helper_methods_cover_core_branches(monkeypatch) -> None:
    client = FairClient(upload_artifacts=True)

    good_stack = SimpleNamespace(active_stack=SimpleNamespace(artifact_store=SimpleNamespace(path="s3://bucket/path/")))
    monkeypatch.setattr(client_module, "Client", lambda: good_stack)
    assert client._artifact_store_prefix() == "s3://bucket/path"

    local_stack = SimpleNamespace(active_stack=SimpleNamespace(artifact_store=SimpleNamespace(path="/tmp/store")))
    monkeypatch.setattr(client_module, "Client", lambda: local_stack)
    assert client._artifact_store_prefix() is None

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(client, "_artifact_store_prefix", lambda: "s3://bucket")
    monkeypatch.setattr(
        client_module,
        "upload_item_assets",
        lambda item, prefix, collection: calls.append((prefix, collection)),
    )
    client._upload_assets_if_remote(_build_item("x"), BASE_MODELS_COLLECTION)
    assert calls == [("s3://bucket", BASE_MODELS_COLLECTION)]

    assert client._dataset_providers_from_properties({"providers": [{"name": "ok"}]}, "item-1") == [{"name": "ok"}]
    with pytest.raises(FairClientError):
        client._dataset_providers_from_properties({}, "item-1")
    with pytest.raises(FairClientError):
        client._dataset_providers_from_properties({"providers": ["bad"]}, "item-1")

    monkeypatch.delenv("FAIR_PREDICT_VERIFY_SSL", raising=False)
    monkeypatch.delenv("ZENML_STORE_VERIFY_SSL", raising=False)
    assert client._predict_verify_ssl() is True
    monkeypatch.setenv("FAIR_PREDICT_VERIFY_SSL", "false")
    assert client._predict_verify_ssl() is False


def test_pipeline_module_and_base_model_resolution(monkeypatch) -> None:
    client = FairClient(stac_api_url="https://stac.example.com", dsn="postgresql://example")
    base_item = _build_base_model_item()
    assert client._pipeline_module_from_item(base_item) == "models.resnet.pipeline"

    missing_source = _build_item("missing-source")
    with pytest.raises(FairClientError):
        client._pipeline_module_from_item(missing_source)

    empty_entrypoint = _build_item("bad-entrypoint")
    empty_entrypoint.add_asset(
        "source-code",
        pystac.Asset(
            href="https://example.com/src",
            extra_fields={"mlm:entrypoint": ""},
        ),
    )
    with pytest.raises(FairClientError):
        client._pipeline_module_from_item(empty_entrypoint)

    # `_resolve_predict_url` reads `mlm:inference-endpoint` from the base-model
    # item. LocalModel items go through `fair:base_model_id` to find their base.
    base_item.add_asset(
        "mlm:inference-endpoint",
        pystac.Asset(
            href="https://dinov3s-buildings.predict.fair.example.com/predict",
            media_type="application/json",
            roles=["mlm:inference-endpoint"],
        ),
    )
    local_model = _build_item("local-model", {"fair:base_model_id": base_item.id})
    backend = DummyBackend(
        {
            (BASE_MODELS_COLLECTION, base_item.id): base_item,
            (LOCAL_MODELS_COLLECTION, local_model.id): local_model,
        }
    )
    monkeypatch.setattr(client, "_get_backend", lambda: backend)

    expected = "https://dinov3s-buildings.predict.fair.example.com/predict"
    assert client._resolve_predict_url(base_item, BASE_MODELS_COLLECTION, None) == expected
    assert client._resolve_predict_url(local_model, LOCAL_MODELS_COLLECTION, None) == expected
    # explicit override wins over the STAC asset
    assert client._resolve_predict_url(base_item, BASE_MODELS_COLLECTION, "http://override") == "http://override"

    broken_local = _build_item("broken-local")
    with pytest.raises(FairClientError):
        client._resolve_predict_url(broken_local, LOCAL_MODELS_COLLECTION, None)


def test_mirror_asset_to_artifact_store_updates_asset_href(monkeypatch) -> None:
    client = FairClient(upload_artifacts=True)
    item = _build_base_model_item()

    monkeypatch.setattr(client, "_artifact_store_prefix", lambda: "s3://bucket")

    class DummyUPath:
        storage: ClassVar[dict[str, bytes]] = {
            "https://example.com/checkpoint.pt": b"weights",
        }

        def __init__(self, path: str, **_kwargs: object) -> None:
            self.path = path

        @property
        def name(self) -> str:
            return Path(self.path).name

        def is_file(self) -> bool:
            return self.path in self.storage

        def is_dir(self) -> bool:
            return False

        def __str__(self) -> str:
            return self.path

        @property
        def protocol(self) -> str:
            return self.path.split("://", 1)[0]

        def read_bytes(self) -> bytes:
            return self.storage[self.path]

        def write_bytes(self, data: bytes) -> None:
            self.storage[self.path] = data

        def open(self, mode: str, **_kwargs: object) -> io.BytesIO:
            if mode == "rb":
                return io.BytesIO(self.storage[self.path])
            path, storage = self.path, self.storage

            class _Writer(io.BytesIO):
                def close(self) -> None:
                    storage[path] = self.getvalue()
                    super().close()

            return _Writer()

    monkeypatch.setattr(client_module, "UPath", DummyUPath)
    monkeypatch.setattr("fair.utils.data.UPath", DummyUPath)
    monkeypatch.setattr(
        client_module,
        "s3_uri_to_http_url",
        lambda path: f"https://cdn.example.com/{path.split('://', 1)[1]}",
    )

    client._mirror_asset_to_artifact_store(item, "checkpoint", BASE_MODELS_COLLECTION)
    assert (
        item.assets["checkpoint"].href
        == "https://cdn.example.com/bucket/base-models/dinov3s-buildings/v1/checkpoint/checkpoint.pt"
    )

    monkeypatch.setattr(client, "_artifact_store_prefix", lambda: None)
    with pytest.raises(FairClientError):
        client._mirror_asset_to_artifact_store(item, "model", BASE_MODELS_COLLECTION)


def test_setup_register_base_model_and_register_dataset_paths(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    init_calls: list[str] = []
    monkeypatch.setattr(client_module.subprocess, "run", lambda cmd, check, capture_output: init_calls.append(cmd[-1]))
    monkeypatch.setattr(client_module, "initialize_catalog", lambda path: init_calls.append(path))

    client = FairClient(catalog_path="catalog.json")
    client.setup()
    assert "init" in init_calls
    assert "catalog.json" in init_calls
    assert (tmp_path / "artifacts").exists()

    backend = DummyBackend()
    item = _build_base_model_item()
    previous = _build_base_model_item("older-model")
    previous.properties["version"] = "1"
    archived: list[str] = []
    ensured: list[str] = []

    monkeypatch.setattr(client, "_get_backend", lambda: backend)
    monkeypatch.setattr(client_module.pystac.Item, "from_file", lambda _: item)
    monkeypatch.setattr(client_module, "validate_item", lambda _: [])
    monkeypatch.setattr(client_module, "validate_model_asset_urls", lambda *args, **kwargs: [])
    monkeypatch.setattr(client_module, "find_previous_active_item", lambda *args, **kwargs: previous)
    monkeypatch.setattr(client_module, "archive_previous_version", lambda *args, **kwargs: archived.append("done"))
    monkeypatch.setattr(client, "_upload_assets_if_remote", lambda *args, **kwargs: None)
    # Pin the cluster probe so the test is hermetic: register only provisions a service
    # when Serving is installed, which must not depend on the host running the tests.
    monkeypatch.setattr(knative_module, "_knative_serving_installed", lambda: False)
    monkeypatch.setattr(knative_module, "ensure_knative_service", lambda published: ensured.append(published.id))

    assert client.register_base_model("base.json") == "dinov3s-buildings"
    assert item.properties["version"] == "2"
    assert archived == ["done"]
    assert ensured == [], "registration does not provision a KNative service when Serving is absent"

    client._stac_api_url = "https://stac.example.com"
    assert client.register_base_model("base.json") == "dinov3s-buildings"
    assert ensured == [], "a remote STAC backend does not provision a KNative service when Serving is absent"
    client._stac_api_url = None

    source_labels = tmp_path / "labels.geojson"
    source_labels.write_text("{}")
    source_chips = tmp_path / "chips"
    source_chips.mkdir()
    source_item = _build_dataset_source_item(str(source_chips), str(source_labels))
    published_dataset = _build_item("published-dataset", {"version": "1"})
    previous_dataset = _build_item("previous-dataset", {"version": "3"})

    monkeypatch.setattr(client_module.pystac.Item, "from_file", lambda _: source_item)
    monkeypatch.setattr(client_module, "count_chips", lambda _: 4)
    monkeypatch.setattr(client_module, "chips_tile_grid", lambda href: None)
    monkeypatch.setattr(client_module, "create_dataset_archive", lambda **kwargs: None)
    monkeypatch.setattr(client_module, "find_previous_active_item", lambda *args, **kwargs: previous_dataset)
    monkeypatch.setattr(client_module, "build_dataset_item", lambda **kwargs: published_dataset)
    monkeypatch.setattr(client_module, "validate_item", lambda _: [])

    assert client._register_dataset_from_item("dataset.json", user_id="anonymous") == "published-dataset"
    assert client.register_dataset("dataset.json") == "published-dataset"
    assert client.register_dataset("dataset.json", user_id="other-user") == "published-dataset"

    monkeypatch.setattr(
        client_module,
        "build_dataset_item",
        lambda **kwargs: _build_item("params-dataset", {"version": "1"}),
    )
    params = client_module.DatasetItemParams(
        label_type="vector",
        label_tasks=["segmentation"],
        label_classes=[{"name": "building"}],
        keywords=["demo"],
        chips_hrefs={"image": str(source_chips)},
        labels_href=str(source_labels),
        title="Demo Dataset",
        description="demo",
        user_id="tester",
        providers=[{"name": "provider"}],
    )
    assert client._register_dataset_from_params(params, user_id="anonymous") == "params-dataset"
    assert client.register_dataset(params) == "params-dataset"


def test_finetune_promote_and_predict_workflows(monkeypatch, tmp_path) -> None:
    base_item = _build_base_model_item()
    dataset_item = _build_item("dataset-1", {"version": "1"})
    local_model = _build_item("local-model", {"fair:base_model_id": base_item.id, "mlm:input": [{"name": "image"}]})
    local_model.add_asset("model", pystac.Asset(href="https://example.com/local-model.onnx"))

    backend = DummyBackend(
        {
            (BASE_MODELS_COLLECTION, base_item.id): base_item,
            (DATASETS_COLLECTION, dataset_item.id): dataset_item,
            (LOCAL_MODELS_COLLECTION, local_model.id): local_model,
        }
    )

    client = FairClient(
        stac_api_url="https://stac.example.com",
        dsn="postgresql://example",
        config_dir=str(tmp_path / "config"),
        upload_artifacts=True,
    )
    monkeypatch.setattr(client, "_get_backend", lambda: backend)
    monkeypatch.setattr(client, "_artifact_store_prefix", lambda: "s3://bucket")
    monkeypatch.setattr(client, "_pipeline_module_from_item", lambda _: "models.demo.pipeline")
    monkeypatch.setattr(client_module, "validate_compatibility", lambda *_: [])
    monkeypatch.setattr(
        client_module,
        "generate_training_config",
        lambda *args, **kwargs: {"steps": {"train_model": {}}},
    )
    monkeypatch.setattr(
        client_module,
        "generate_inference_config",
        lambda *args, **kwargs: {"steps": {"predict": {}}},
    )

    tracker = SimpleNamespace(name="mlflow")
    zenml_client = SimpleNamespace(
        active_stack_model=SimpleNamespace(components={client_module.StackComponentType.EXPERIMENT_TRACKER: [tracker]}),
        list_model_versions=lambda **kwargs: [SimpleNamespace(number=7, id="mv-1")],
        list_model_version_pipeline_run_links=lambda **kwargs: SimpleNamespace(
            items=[
                SimpleNamespace(
                    pipeline_run=SimpleNamespace(
                        steps={
                            "train_model": SimpleNamespace(
                                config=SimpleNamespace(
                                    parameters={
                                        "base_model_id": base_item.id,
                                        "dataset_id": dataset_item.id,
                                    }
                                )
                            )
                        },
                        config=SimpleNamespace(parameters={}),
                    )
                )
            ]
        ),
    )
    monkeypatch.setattr(client_module, "Client", lambda: zenml_client)
    monkeypatch.setattr(client, "_adapt_labels", lambda *args: str(tmp_path / "labels"))

    training_run = SimpleNamespace(id="train-run", status="completed")
    prediction_run = SimpleNamespace(
        id="predict-run",
        status="completed",
        steps={"predict": SimpleNamespace(outputs={"predictions": [DummyOutput({"ok": True})]})},
    )
    training_pipeline = DummyPipeline(training_run)
    inference_pipeline = DummyPipeline(prediction_run)
    fake_module = SimpleNamespace(training_pipeline=training_pipeline, inference_pipeline=inference_pipeline)
    monkeypatch.setattr(client_module.importlib, "import_module", lambda _: fake_module)
    monkeypatch.setattr(client_module, "promote_model_version", lambda *args, **kwargs: None)
    publish_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        client_module,
        "publish_promoted_model",
        lambda **kwargs: publish_calls.append(kwargs) or _build_item("promoted-model", {"version": "7"}),
    )
    upload_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        client_module,
        "upload_local_directory",
        lambda path, remote: upload_calls.append((str(path), remote)),
    )

    assert (
        client.finetune(base_model_id=base_item.id, dataset_id=dataset_item.id, model_name="demo-model") == "demo-model"
    )
    providers = [{"name": "mapper", "roles": ["producer"]}]
    assert client.promote("demo-model", providers=providers) == "promoted-model"
    assert publish_calls[-1]["providers"] == providers
    assert client.predict(local_model.id, {"image": str(tmp_path)}) == {"ok": True}
    assert upload_calls[-1][1] == f"s3://bucket/predict/{local_model.id}/input/image"

    broken_backend = DummyBackend({(BASE_MODELS_COLLECTION, base_item.id): base_item})
    monkeypatch.setattr(client, "_get_backend", lambda: broken_backend)
    with pytest.raises(FairClientError):
        client.finetune(base_model_id=base_item.id, dataset_id="missing", model_name="demo-model")


def test_predict_resolves_base_model_when_not_local(monkeypatch, tmp_path) -> None:
    base_item = _build_base_model_item()
    backend = DummyBackend({(BASE_MODELS_COLLECTION, base_item.id): base_item})

    client = FairClient(
        stac_api_url="https://stac.example.com",
        dsn="postgresql://example",
        config_dir=str(tmp_path / "config"),
        upload_artifacts=False,
    )
    monkeypatch.setattr(client, "_get_backend", lambda: backend)
    monkeypatch.setattr(client, "_artifact_store_prefix", lambda: "s3://bucket")
    monkeypatch.setattr(client, "_pipeline_module_from_item", lambda _: "models.demo.pipeline")
    monkeypatch.setattr(client_module, "generate_inference_config", lambda *args, **kwargs: {"steps": {"predict": {}}})
    prediction_run = SimpleNamespace(
        id="predict-run",
        status="completed",
        steps={"predict": SimpleNamespace(outputs={"predictions": [DummyOutput({"ok": True})]})},
    )
    fake_module = SimpleNamespace(inference_pipeline=DummyPipeline(prediction_run))
    monkeypatch.setattr(client_module.importlib, "import_module", lambda _: fake_module)

    assert client.predict(base_item.id, {"image": str(tmp_path)}) == {"ok": True}

    monkeypatch.setattr(client, "_get_backend", lambda: DummyBackend({}))
    with pytest.raises(FairClientError, match="not found in local-models or base-models"):
        client.predict("ghost", {"image": str(tmp_path)})


def test_predict_live_error_paths_and_success(monkeypatch, tmp_path) -> None:
    base_item = _build_base_model_item()
    local_model = _build_item("local-model", {"fair:base_model_id": base_item.id, "mlm:input": [{"name": "image"}]})
    local_model.add_asset("model", pystac.Asset(href="https://example.com/local-model.onnx"))

    backend = DummyBackend(
        {
            (BASE_MODELS_COLLECTION, base_item.id): base_item,
            (LOCAL_MODELS_COLLECTION, local_model.id): local_model,
        }
    )
    client = FairClient(stac_api_url="https://stac.example.com", dsn="postgresql://example", upload_artifacts=True)
    monkeypatch.setattr(client, "_get_backend", lambda: backend)
    monkeypatch.setattr(client, "_artifact_store_prefix", lambda: "s3://bucket")

    captured: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> DummyResponse:
        captured["url"] = url
        captured["kwargs"] = kwargs
        return DummyResponse({"ok": True})

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setenv("FAIR_PREDICT_VERIFY_SSL", "no")

    image_uri = "https://tiles.example.com/{z}/{x}/{y}"
    bbox = [85.5, 27.6, 85.52, 27.63]
    zoom = 18
    # `predict_base_url` is now the full URL (not a host to which a service path
    # gets appended), matching the behavior used by FairClient.predict_live
    # callers that point at a specific port-forwarded ksvc during dev.
    predict_base_url = "https://predict.example.com/predict"

    result = client.predict_live(
        local_model.id,
        imagery={"image": image_uri},
        bbox=bbox,
        zoom=zoom,
        predict_base_url=predict_base_url,
        collection=LOCAL_MODELS_COLLECTION,
    )
    assert result == {"ok": True}
    assert captured["url"] == predict_base_url
    assert captured["kwargs"]["verify"] is False
    sent = captured["kwargs"]["json"]
    assert sent["imagery"] == {"image": image_uri}
    assert sent["bbox"] == bbox
    assert sent["zoom"] == zoom
    assert "input_images" not in sent

    missing_model_backend = DummyBackend()
    monkeypatch.setattr(client, "_get_backend", lambda: missing_model_backend)
    with pytest.raises(FairClientError):
        client.predict_live(
            "missing",
            imagery={"image": image_uri},
            bbox=bbox,
            zoom=zoom,
            predict_base_url=predict_base_url,
        )

    no_asset_item = _build_item("no-asset")
    no_asset_backend = DummyBackend({(LOCAL_MODELS_COLLECTION, no_asset_item.id): no_asset_item})
    monkeypatch.setattr(client, "_get_backend", lambda: no_asset_backend)
    with pytest.raises(FairClientError):
        client.predict_live(
            no_asset_item.id,
            imagery={"image": image_uri},
            bbox=bbox,
            zoom=zoom,
            predict_base_url=predict_base_url,
        )


def test_knative_helpers_and_service_upsert(monkeypatch) -> None:
    assert knative_module.knative_service_name("Model_Name") == "model-name"
    assert knative_module.knative_service_host("model-name") == "model-name.predict.svc.cluster.local"
    assert (
        knative_module.public_predict_url("Model_Name", "fair.example.com")
        == "https://model-name.predict.fair.example.com/predict"
    )
    assert knative_module._serving_module("models.x.pipeline:run") == "models.x.predict"
    assert knative_module._serving_module("lac_models.bogota_trees:predict") == "lac_models.bogota_trees"
    with pytest.raises(ValueError):
        knative_module._serving_module("pkg.module")

    manifest = knative_module.build_knative_manifest(_build_base_model_item())
    assert manifest["metadata"]["name"] == "dinov3s-buildings"
    assert manifest["spec"]["template"]["spec"]["containers"][0]["image"] == "https://example.com/model.onnx"
    env = manifest["spec"]["template"]["spec"]["containers"][0]["env"]
    assert {"name": "MODEL_MODULE", "value": "models.resnet.predict"} in env

    missing_inference = _build_item("missing-inference")
    missing_inference.add_asset(
        "source-code",
        pystac.Asset(href="https://example.com/src", extra_fields={"mlm:entrypoint": "pkg.module:run"}),
    )
    with pytest.raises(KeyError):
        knative_module.build_knative_manifest(missing_inference)

    missing_source = _build_item("missing-source")
    missing_source.add_asset("mlm:inference", pystac.Asset(href="https://example.com/model.onnx"))
    with pytest.raises(KeyError):
        knative_module.build_knative_manifest(missing_source)

    created: list[str] = []
    patched: list[str] = []
    knative_module._upsert_resource(
        read=lambda: (_ for _ in ()).throw(DummyApiException(status=404)),
        create=lambda: created.append("created"),
        patch=lambda: patched.append("patched"),
    )
    knative_module._upsert_resource(
        read=lambda: {"ok": True},
        create=lambda: created.append("should-not-create"),
        patch=lambda: patched.append("patched"),
    )
    assert created == ["created"]
    assert patched == ["patched"]

    api = DummyCustomObjectsApi(
        items=[{"metadata": {"name": "dinov3s-buildings"}}],
        missing_names={"dinov3s-buildings"},
    )
    knative_module._upsert_knative_service(api, manifest, knative_module.DEFAULT_NAMESPACE)
    assert api.created[0]["metadata"]["name"] == "dinov3s-buildings"
    api.missing_names.clear()
    knative_module._upsert_knative_service(api, manifest, knative_module.DEFAULT_NAMESPACE)
    assert api.patched[-1]["metadata"]["name"] == "dinov3s-buildings"

    # ensure_knative_service: happy upsert + fail-loud when Serving is absent
    upserted: list[str] = []
    monkeypatch.setattr(knative_module, "_upsert_knative_service", lambda *args: upserted.append("service"))
    monkeypatch.setattr(knative_module, "_custom_objects_api", lambda: api)
    monkeypatch.setattr(knative_module, "_knative_serving_installed", lambda: True)
    knative_module.ensure_knative_service(_build_base_model_item())
    monkeypatch.setattr(knative_module, "_knative_serving_installed", lambda: False)
    with pytest.raises(knative_module.KnativeNotInstalledError):
        knative_module.ensure_knative_service(_build_base_model_item())
    assert upserted == ["service"]

    delete_api = DummyCustomObjectsApi()
    monkeypatch.setattr(knative_module, "_custom_objects_api", lambda: delete_api)
    knative_module.delete_knative_service("missing-service")
    knative_module.delete_knative_service("good-service")
    assert delete_api.deleted == ["good-service"]
    with pytest.raises(DummyApiException):
        knative_module.delete_knative_service("broken-service")


def test_knative_serving_installed_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    from kubernetes import client, config

    monkeypatch.setattr(config, "load_incluster_config", lambda: None)

    monkeypatch.setattr(
        client,
        "ApisApi",
        lambda: SimpleNamespace(
            get_api_versions=lambda: SimpleNamespace(groups=[SimpleNamespace(name=knative_module.KNATIVE_GROUP)])
        ),
    )
    assert knative_module._knative_serving_installed() is True

    monkeypatch.setattr(
        client,
        "ApisApi",
        lambda: SimpleNamespace(get_api_versions=lambda: SimpleNamespace(groups=[SimpleNamespace(name="other.io")])),
    )
    assert knative_module._knative_serving_installed() is False

    def _raise_config(*_: Any, **__: Any) -> None:
        raise config.ConfigException("no kubeconfig")

    monkeypatch.setattr(config, "load_incluster_config", _raise_config)
    monkeypatch.setattr(config, "load_kube_config", _raise_config)
    assert knative_module._knative_serving_installed() is False


def test_public_urls_and_health_url() -> None:
    assert knative_module.public_service_url("Model_Name", "fair.example.com") == (
        "https://model-name.predict.fair.example.com"
    )
    assert knative_module.health_url("https://model-name.predict.fair.example.com/predict") == (
        "https://model-name.predict.fair.example.com/health"
    )
    # Query strings and non-standard paths still resolve to the same probe.
    assert knative_module.health_url("http://localhost:8090/predict?debug=1") == "http://localhost:8090/health"
    with pytest.raises(ValueError, match="absolute URL"):
        knative_module.health_url("/predict")


def test_probe_service_health(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def _respond(status_code: int):
        def _get(url: str, **kwargs: Any) -> Any:
            captured["url"] = url
            captured["kwargs"] = kwargs
            return SimpleNamespace(status_code=status_code)

        return _get

    monkeypatch.setattr(httpx, "get", _respond(200))
    knative_module.probe_service_health("https://svc.predict.example.com/health", timeout=5.0, verify=False)
    assert captured["url"] == "https://svc.predict.example.com/health"
    assert captured["kwargs"] == {"timeout": 5.0, "verify": False}

    monkeypatch.setattr(httpx, "get", _respond(503))
    with pytest.raises(knative_module.KnativeServiceUnavailableError, match="HTTP 503"):
        knative_module.probe_service_health("https://svc.predict.example.com/health")

    def _raise(url: str, **_: Any) -> Any:
        raise httpx.ConnectError("name resolution failed")

    monkeypatch.setattr(httpx, "get", _raise)
    with pytest.raises(knative_module.KnativeServiceUnavailableError, match="unreachable"):
        knative_module.probe_service_health("https://svc.predict.example.com/health")


def test_knative_service_status(monkeypatch: pytest.MonkeyPatch) -> None:
    class StatusApi:
        def __init__(self, status: dict[str, Any]) -> None:
            self._status = status
            self.requested: str | None = None

        def get_namespaced_custom_object(self, *, name: str, **_: Any) -> dict[str, Any]:
            self.requested = name
            return {"metadata": {"name": name}, "status": self._status}

    ready_api = StatusApi(
        {
            "conditions": [{"type": "ConfigurationsReady", "status": "True"}, {"type": "Ready", "status": "True"}],
            "url": "https://model-name.predict.example.com",
        }
    )
    monkeypatch.setattr(knative_module, "_custom_objects_api", lambda: ready_api)
    assert knative_module.knative_service_status("Model_Name") == ("True", "https://model-name.predict.example.com")
    assert ready_api.requested == "model-name"

    monkeypatch.setattr(knative_module, "_custom_objects_api", lambda: StatusApi({}))
    assert knative_module.knative_service_status("model-name", namespace="serving") == ("Unknown", "")


def _gated_client(monkeypatch: pytest.MonkeyPatch, item: pystac.Item) -> tuple[FairClient, DummyBackend]:
    backend = DummyBackend()
    client = FairClient(catalog_path="catalog.json")
    monkeypatch.setattr(client, "_get_backend", lambda: backend)
    monkeypatch.setattr(client_module.pystac.Item, "from_file", lambda _: item)
    monkeypatch.setattr(client_module, "validate_item", lambda _: [])
    monkeypatch.setattr(client_module, "validate_model_asset_urls", lambda *args, **kwargs: [])
    monkeypatch.setattr(client_module, "find_previous_active_item", lambda *args, **kwargs: None)
    monkeypatch.setattr(client, "_upload_assets_if_remote", lambda *args, **kwargs: None)
    return client, backend


def test_register_base_model_records_endpoint_when_service_is_live(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAIR_PREDICT_DOMAIN", "fair.example.com")
    monkeypatch.setenv("FAIR_KNATIVE_HEALTH_TIMEOUT", "12")
    item = _build_base_model_item()
    client, backend = _gated_client(monkeypatch, item)

    probed: dict[str, Any] = {}
    monkeypatch.setattr(
        knative_module,
        "probe_service_health",
        lambda url, **kwargs: probed.update(url=url, **kwargs),
    )

    assert client.register_base_model("base.json") == "dinov3s-buildings"
    assert probed["url"] == "https://dinov3s-buildings.predict.fair.example.com/health"
    assert probed["timeout"] == 12.0
    assert item.assets["mlm:inference-endpoint"].href == ("https://dinov3s-buildings.predict.fair.example.com/predict")
    assert [collection for collection, _ in backend.published] == [BASE_MODELS_COLLECTION]


def test_register_base_model_rejects_a_dead_predict_service(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAIR_PREDICT_DOMAIN", "fair.example.com")
    item = _build_base_model_item()
    client, backend = _gated_client(monkeypatch, item)

    def _unavailable(url: str, **_: Any) -> None:
        raise knative_module.KnativeServiceUnavailableError(f"{url} returned HTTP 404, expected 200")

    monkeypatch.setattr(knative_module, "probe_service_health", _unavailable)

    with pytest.raises(FairClientError, match="fair knative register"):
        client.register_base_model("base.json")
    assert backend.published == [], "a dead service must leave nothing published"


def test_register_base_model_probes_the_endpoint_declared_on_the_item(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAIR_PREDICT_DOMAIN", "fair.example.com")
    item = _build_base_model_item()
    item.add_asset(
        "mlm:inference-endpoint",
        pystac.Asset(href="https://serving.internal:8443/predict", roles=["mlm:inference-endpoint"]),
    )
    client, _ = _gated_client(monkeypatch, item)

    probed: list[str] = []
    monkeypatch.setattr(knative_module, "probe_service_health", lambda url, **_: probed.append(url))

    assert client.register_base_model("base.json") == "dinov3s-buildings"
    assert probed == ["https://serving.internal:8443/health"]
    assert item.assets["mlm:inference-endpoint"].href == "https://serving.internal:8443/predict"


def test_register_base_model_skips_the_probe_without_a_domain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAIR_PREDICT_DOMAIN", raising=False)
    item = _build_base_model_item()
    client, backend = _gated_client(monkeypatch, item)

    def _fail(*_: Any, **__: Any) -> None:
        raise AssertionError("local-dev registration must not probe any service")

    monkeypatch.setattr(knative_module, "probe_service_health", _fail)

    assert client.register_base_model("base.json") == "dinov3s-buildings"
    assert "mlm:inference-endpoint" not in item.assets
    assert len(backend.published) == 1


@pytest.mark.parametrize(
    ("pin_images", "expected_href"),
    [
        (True, "ghcr.io/hotosm/fair-models/demo@sha256:abc"),
        (False, "ghcr.io/hotosm/fair-models/demo:ci"),
    ],
)
def test_register_base_model_pins_images_only_when_asked(
    monkeypatch: pytest.MonkeyPatch, pin_images: bool, expected_href: str
) -> None:
    monkeypatch.delenv("FAIR_PREDICT_DOMAIN", raising=False)
    item = _build_base_model_item()
    item.assets["mlm:training"].href = "ghcr.io/hotosm/fair-models/demo:ci"
    client, backend = _gated_client(monkeypatch, item)
    client._stac_api_url = "http://stac.example.com"
    monkeypatch.setattr(knative_module, "_knative_serving_installed", lambda: False)
    monkeypatch.setattr(
        client_module.registry, "resolve_digest", lambda ref, **_: f"{ref.rsplit(':', 1)[0]}@sha256:abc"
    )

    client.register_base_model("base.json", pin_images=pin_images)

    assert item.assets["mlm:training"].href == expected_href
    assert len(backend.published) == 1


def _revision(name: str, digest: str, ready: str, message: str = "") -> dict[str, Any]:
    return {
        "metadata": {"name": name, "annotations": {knative_module.TEMPLATE_HASH_ANNOTATION: digest}},
        "status": {"conditions": [{"type": "Ready", "status": ready, "message": message}]},
    }


class _ReadyApi:
    def __init__(self, revisions: list[dict[str, Any]], service_ready: str = "True") -> None:
        self._revisions = revisions
        self._service_ready = service_ready

    def get_namespaced_custom_object(self, **_: Any) -> dict[str, Any]:
        status = {"observedGeneration": 2, "conditions": [{"type": "Ready", "status": self._service_ready}]}
        return {"metadata": {"generation": 2}, "status": status}

    def list_namespaced_custom_object(self, **_: Any) -> dict[str, Any]:
        return {"items": self._revisions}


def test_wait_returns_the_new_revision_while_the_service_still_reports_the_old_failure() -> None:
    api = _ReadyApi(
        [_revision("svc-00009", "old", "False", "exit code 1"), _revision("svc-00010", "new", "True")],
        service_ready="False",
    )
    assert knative_module._wait_until_ready(api, "svc", "predict", "new", 5) == "svc-00010"


def test_wait_raises_when_the_new_revision_fails() -> None:
    api = _ReadyApi([_revision("svc-00010", "new", "False", "exit code 1")])
    with pytest.raises(knative_module.KnativeServiceUnavailableError, match="exit code 1"):
        knative_module._wait_until_ready(api, "svc", "predict", "new", 5)


def test_wait_times_out_before_the_new_revision_exists() -> None:
    api = _ReadyApi([_revision("svc-00009", "old", "True")])
    with pytest.raises(knative_module.KnativeServiceUnavailableError, match="not ready within"):
        knative_module._wait_until_ready(api, "svc", "predict", "new", 0)


def test_routed_wait_returns_once_the_service_is_ready() -> None:
    knative_module._wait_until_routed(_ReadyApi([], service_ready="True"), "svc", "predict", 0)


def test_routed_wait_times_out_while_the_route_is_not_ready() -> None:
    with pytest.raises(knative_module.KnativeServiceUnavailableError, match="not serving its revision"):
        knative_module._wait_until_routed(_ReadyApi([], service_ready="False"), "svc", "predict", 0)


def test_node_pool_selector_key(monkeypatch: pytest.MonkeyPatch) -> None:
    item = _build_base_model_item()
    item.properties["fair:node_pool"] = "ml-big8"

    monkeypatch.setenv("FAIR_KNATIVE_NODE_SELECTOR_KEY", "example.com/pool")
    manifest = knative_module.build_knative_manifest(item)
    assert manifest["spec"]["template"]["spec"]["nodeSelector"] == {"example.com/pool": "ml-big8"}

    monkeypatch.delenv("FAIR_KNATIVE_NODE_SELECTOR_KEY", raising=False)
    manifest = knative_module.build_knative_manifest(item)
    assert "nodeSelector" not in manifest["spec"]["template"]["spec"]


def test_min_scale_annotation_from_stac() -> None:
    key = "autoscaling.knative.dev/min-scale"
    item = _build_base_model_item()
    before = knative_module.build_knative_manifest(item)["spec"]["template"]["metadata"]["annotations"][key]

    item.properties["fair:min_scale"] = 1
    after = knative_module.build_knative_manifest(item)["spec"]["template"]["metadata"]["annotations"][key]

    assert before != "1"
    assert after == "1"


def test_ensure_knative_service_verifies_when_timeout_set(monkeypatch: pytest.MonkeyPatch) -> None:
    waited: list[str] = []
    monkeypatch.setattr(knative_module, "_knative_serving_installed", lambda: True)
    monkeypatch.setattr(knative_module, "_custom_objects_api", lambda: _ReadyApi([]))
    monkeypatch.setattr(knative_module, "_upsert_knative_service", lambda *_: None)
    monkeypatch.setattr(
        knative_module, "_wait_until_ready", lambda *a: waited.append(a[1]) or "dinov3s-buildings-00002"
    )
    patches: list[dict[str, Any]] = []
    monkeypatch.setattr(knative_module, "_patch_service", lambda *a: patches.append(a[3]))
    monkeypatch.setenv("FAIR_KNATIVE_VERIFY_TIMEOUT", "5")
    knative_module.ensure_knative_service(_build_base_model_item())
    assert waited == ["dinov3s-buildings"]
    assert patches == [{"spec": {"traffic": [{"revisionName": "dinov3s-buildings-00002", "percent": 100}]}}]


_CHIPS_GRID = (mercantile.Tile(233651, 2**18, 19), "OAM-{TileCol}-{TileRow}-{TileMatrix}.tif")


def _register_from_item(monkeypatch, tmp_path, source_item: pystac.Item) -> tuple[pystac.Item, dict[str, Any]]:
    monkeypatch.chdir(tmp_path)
    source_item.properties["providers"] = [{"name": "provider", "roles": ["producer"]}]
    backend = DummyBackend()
    archived: list[dict[str, Any]] = []

    client = FairClient(catalog_path="catalog.json")
    monkeypatch.setattr(client, "_get_backend", lambda: backend)
    monkeypatch.setattr(client, "_upload_assets_if_remote", lambda *args, **kwargs: None)
    monkeypatch.setattr(client_module.pystac.Item, "from_file", lambda _: source_item)
    monkeypatch.setattr(client_module, "count_chips", lambda _: 4)
    monkeypatch.setattr(client_module, "chips_tile_grid", lambda href: _CHIPS_GRID if "chips-post" in href else None)
    monkeypatch.setattr(client_module, "find_previous_active_item", lambda *args, **kwargs: None)
    monkeypatch.setattr(client_module, "validate_item", lambda _: [])
    monkeypatch.setattr(client_module, "create_dataset_archive", lambda **kwargs: archived.append(kwargs))

    client._register_dataset_from_item("dataset.json", user_id="tester")
    return backend.published[0][1], archived[0]


def _imagery_links(item: pystac.Item) -> dict[str | None, str | None]:
    return {link.title: link.get_href() for link in item.links if link.rel == "source"}


def test_register_dataset_from_item_keeps_the_chips_and_imagery_of_each_input(monkeypatch, tmp_path) -> None:
    source_item = _build_item(
        "dataset-source",
        {
            "title": "Damage",
            "label:type": "vector",
            "label:classes": [{"name": "damage", "classes": ["destroyed"]}],
            "keywords": ["demo"],
        },
    )
    source_item.add_asset("labels", pystac.Asset(href=str(tmp_path / "labels.geojson")))
    for name in ("post", "pre"):
        source_item.add_asset(f"chips-{name}", pystac.Asset(href=str(tmp_path / f"chips-{name}")))
        source_item.add_link(
            pystac.Link(
                rel="source", target=f"https://example.com/{name}/{{z}}/{{x}}/{{y}}", title=f"Imagery for input {name}"
            )
        )

    source_item.properties["tiles:tile_matrix_set"] = {"tileMatrix": [{"tileWidth": 256}]}

    published, archived = _register_from_item(monkeypatch, tmp_path, source_item)

    assert published.properties["gsd"] == 0.299
    assert published.properties["tiles:tile_matrix_set"]["tileMatrix"][0]["tileWidth"] == 256
    assert {key: published.assets[key].href for key in ("chips-post", "chips-pre")} == {
        "chips-post": str(tmp_path / "chips-post"),
        "chips-pre": str(tmp_path / "chips-pre"),
    }
    assert _imagery_links(published) == {
        "Imagery for input post": "https://example.com/post/{z}/{x}/{y}",
        "Imagery for input pre": "https://example.com/pre/{z}/{x}/{y}",
    }
    assert archived["chips_dirs"] == {"post": str(tmp_path / "chips-post"), "pre": str(tmp_path / "chips-pre")}


def test_register_dataset_from_a_legacy_item_names_its_chips_and_imagery_image(monkeypatch, tmp_path) -> None:
    source_item = _build_dataset_source_item(str(tmp_path / "chips"), str(tmp_path / "labels.geojson"))

    published, archived = _register_from_item(monkeypatch, tmp_path, source_item)

    assert published.assets["chips-image"].href == str(tmp_path / "chips")
    assert "chips" not in published.assets
    assert _imagery_links(published) == {"Imagery for input image": "https://example.com/imagery.tif"}
    assert archived["chips_dirs"] == {"image": str(tmp_path / "chips")}


def test_register_dataset_from_params_archives_and_publishes_pre_event_chips(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    labels = tmp_path / "labels.geojson"
    labels.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [85.5, 27.6]},
                        "properties": {},
                    }
                ],
            }
        )
    )
    backend = DummyBackend()
    archived: list[dict[str, Any]] = []

    client = FairClient(catalog_path="catalog.json")
    monkeypatch.setattr(client, "_get_backend", lambda: backend)
    monkeypatch.setattr(client, "_upload_assets_if_remote", lambda *args, **kwargs: None)
    monkeypatch.setattr(client_module, "count_chips", lambda _: 4)
    monkeypatch.setattr(client_module, "chips_tile_grid", lambda href: None)
    monkeypatch.setattr(client_module, "find_previous_active_item", lambda *args, **kwargs: None)
    monkeypatch.setattr(client_module, "validate_item", lambda _: [])
    monkeypatch.setattr(client_module, "create_dataset_archive", lambda **kwargs: archived.append(kwargs))

    params = client_module.DatasetItemParams(
        label_type="vector",
        label_tasks=["segmentation"],
        label_classes=[{"name": "damage", "classes": ["destroyed"]}],
        keywords=["building"],
        chips_hrefs={"post": str(tmp_path / "chips-post"), "pre": str(tmp_path / "chips-pre")},
        labels_href=str(labels),
        title="Damage Dataset",
        description="demo",
        user_id="tester",
        providers=[{"name": "provider", "roles": ["producer"]}],
    )
    client._register_dataset_from_params(params, user_id="tester")

    assert archived[0]["chips_dirs"] == {"post": str(tmp_path / "chips-post"), "pre": str(tmp_path / "chips-pre")}
    assert backend.published[0][1].assets["chips-pre"].href.endswith("chips-pre")


def test_register_dataset_from_params_describes_the_chip_grid_at_the_given_chip_size(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    chips = tmp_path / "chips"
    chips.mkdir()
    for x in (233651, 233652):
        (chips / f"OAM-{x}-{2**18}-19.tif").write_bytes(b"x")
    point = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [85.5, 27.6]}, "properties": {}}
    (tmp_path / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [point]}))
    backend = DummyBackend()
    client = FairClient(catalog_path="catalog.json")
    monkeypatch.setattr(client, "_get_backend", lambda: backend)
    monkeypatch.setattr(client, "_upload_assets_if_remote", lambda *args, **kwargs: None)
    monkeypatch.setattr(client_module, "find_previous_active_item", lambda *args, **kwargs: None)
    monkeypatch.setattr(client_module, "validate_item", lambda _: [])
    monkeypatch.setattr(client_module, "create_dataset_archive", lambda **kwargs: None)

    params = client_module.DatasetItemParams(
        label_type="vector",
        label_tasks=["segmentation"],
        label_classes=[{"name": "building", "classes": ["building"]}],
        keywords=["building"],
        chips_hrefs={"image": str(chips)},
        labels_href=str(tmp_path / "labels.geojson"),
        title="Buildings",
        description="demo",
        user_id="tester",
        providers=[{"name": "provider", "roles": ["producer"]}],
        chip_size=512,
    )
    client._register_dataset_from_params(params, user_id="tester")

    item = backend.published[0][1]
    matrix = item.properties["tiles:tile_matrix_set"]["tileMatrix"][0]
    assert (matrix["identifier"], matrix["tileWidth"], item.properties["gsd"]) == ("19", 512, 0.149)
    assert item.extra_fields["asset_templates"]["chips-image"]["href"] == (
        f"{chips}/OAM-{{TileCol}}-{{TileRow}}-{{TileMatrix}}.tif"
    )


@pytest.mark.parametrize(
    ("given", "bundle", "size", "has_grid"),
    [(512, None, 512, True), (None, {"labels_parquet": "labels.parquet"}, 256, False)],
)
def test_register_dataset_from_params_records_the_given_or_measured_chip_size(
    monkeypatch, tmp_path, given, bundle, size, has_grid
) -> None:
    monkeypatch.chdir(tmp_path)
    chips = tmp_path / "chips"
    chips.mkdir()
    for x in (233651, 233652):
        (chips / f"OAM-{x}-{2**18}-19.tif").write_bytes(b"x")
    point = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [85.5, 27.6]}, "properties": {}}
    (tmp_path / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [point]}))
    backend = DummyBackend()
    client = FairClient(catalog_path="catalog.json")
    monkeypatch.setattr(client, "_get_backend", lambda: backend)
    monkeypatch.setattr(client, "_upload_assets_if_remote", lambda *args, **kwargs: None)
    monkeypatch.setattr(client_module, "find_previous_active_item", lambda *args, **kwargs: None)
    monkeypatch.setattr(client_module, "validate_item", lambda _: [])
    monkeypatch.setattr(client_module, "first_chip_width", lambda _: 256)
    monkeypatch.setattr(client_module, "create_dataset_archive", lambda **kwargs: None)

    params = client_module.DatasetItemParams(
        label_type="vector",
        label_tasks=["segmentation"],
        label_classes=[{"name": "building", "classes": ["building"]}],
        keywords=["building"],
        chips_hrefs={"image": str(chips)},
        labels_href=str(tmp_path / "labels.geojson"),
        title="Buildings",
        description="demo",
        user_id="tester",
        providers=[{"name": "provider", "roles": ["producer"]}],
        chip_size=given,
        bundle_hrefs=bundle,
    )
    client._register_dataset_from_params(params, user_id="tester")

    item = backend.published[0][1]
    assert item.assets["chips-image"].extra_fields["proj:shape"] == [size, size]
    assert PROJECTION_SCHEMA in item.stac_extensions
    assert ("tiles:tile_matrix_set" in item.properties) is has_grid


def _client_with_catalog(monkeypatch, tmp_path, backend: DummyBackend) -> FairClient:
    client = FairClient(stac_api_url="https://stac.example.com", config_dir=str(tmp_path))
    monkeypatch.setattr(client, "_get_backend", lambda: backend)
    monkeypatch.setattr(client, "_artifact_store_prefix", lambda: None)
    monkeypatch.setattr(client, "_pipeline_module_from_item", lambda _: "models.demo.pipeline")
    return client


def test_submit_predict_rejects_a_local_model_without_a_base_model_id(monkeypatch, tmp_path) -> None:
    local_model = _build_item("local-model", {"mlm:input": [{"name": "image"}]})
    client = _client_with_catalog(
        monkeypatch, tmp_path, DummyBackend({(LOCAL_MODELS_COLLECTION, "local-model"): local_model})
    )

    with pytest.raises(FairClientError, match="missing 'fair:base_model_id'"):
        client.submit_predict(local_model_id="local-model", input_images={"image": "s3://bucket/input"})


def test_submit_predict_fails_when_the_base_model_is_missing(monkeypatch, tmp_path) -> None:
    local_model = _build_item("local-model", {"fair:base_model_id": "gone", "mlm:input": [{"name": "image"}]})
    client = _client_with_catalog(
        monkeypatch, tmp_path, DummyBackend({(LOCAL_MODELS_COLLECTION, "local-model"): local_model})
    )

    with pytest.raises(KeyError, match="gone"):
        client.submit_predict(local_model_id="local-model", input_images={"image": "s3://bucket/input"})


def test_submit_predict_passes_params_to_the_inference_config(monkeypatch, tmp_path) -> None:
    local_model = _build_item(
        "local-model",
        {
            "fair:base_model_id": "base",
            "mlm:input": [{"name": "image"}],
            "mlm:hyperparameters": {"inference.confidence_threshold": 0.5},
            "fair:hyperparameters_spec": [{"key": "confidence_threshold", "type": "float", "default": 0.5}],
        },
    )
    base_model = _build_item("base", {"fair:memory_limit": "8Gi"})
    backend = DummyBackend(
        {(LOCAL_MODELS_COLLECTION, local_model.id): local_model, (BASE_MODELS_COLLECTION, base_model.id): base_model}
    )
    client = FairClient(stac_api_url="https://stac.example.com", config_dir=str(tmp_path))
    config_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(client, "_get_backend", lambda: backend)
    monkeypatch.setattr(client, "_artifact_store_prefix", lambda: None)
    monkeypatch.setattr(client, "_pipeline_module_from_item", lambda _: "models.demo.pipeline")
    monkeypatch.setattr(
        client_module,
        "generate_inference_config",
        lambda *args, **kwargs: config_calls.append((args, kwargs)) or {"parameters": {}},
    )
    run = SimpleNamespace(id="predict-run", status="running")
    fake_module = SimpleNamespace(inference_pipeline=DummyPipeline(run))
    monkeypatch.setattr(client_module.importlib, "import_module", lambda _: fake_module)

    run_id = client.submit_predict(
        local_model_id=local_model.id, input_images={"image": "s3://bucket/input"}, params={"confidence_threshold": 0.8}
    )

    assert run_id == "predict-run"
    args, kwargs = config_calls[0]
    assert args[2] == {"confidence_threshold": 0.8}
    assert kwargs["resources_item"] is base_model


@pytest.mark.parametrize(
    ("input_images", "params"),
    [({"post": "/tmp/chips"}, None), ({"image": "/tmp/chips"}, {"epochs": 3})],
)
def test_predict_checks_imagery_and_params_before_uploading(monkeypatch, tmp_path, input_images, params) -> None:
    local_model = _build_item(
        "local-model",
        {
            "fair:base_model_id": "base",
            "mlm:input": [{"name": "image"}],
            "mlm:hyperparameters": {"inference.confidence_threshold": 0.5},
            "fair:hyperparameters_spec": [{"key": "confidence_threshold", "type": "float", "default": 0.5}],
        },
    )
    client = FairClient(stac_api_url="https://stac.example.com", config_dir=str(tmp_path), upload_artifacts=True)
    monkeypatch.setattr(
        client, "_get_backend", lambda: DummyBackend({(LOCAL_MODELS_COLLECTION, local_model.id): local_model})
    )
    monkeypatch.setattr(client, "_artifact_store_prefix", lambda: "s3://bucket")
    monkeypatch.setattr(client, "_pipeline_module_from_item", lambda _: "models.demo.pipeline")
    uploads: list[tuple[str, str]] = []
    monkeypatch.setattr(
        client_module, "upload_local_directory", lambda path, remote: uploads.append((str(path), remote))
    )

    with pytest.raises(ValueError):
        client.submit_predict(local_model_id=local_model.id, input_images=input_images, params=params)
    assert uploads == []


@pytest.fixture
def deletable_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[FairClient, StacCatalogManager]:
    catalog_path = str(tmp_path / "catalog.json")
    initialize_catalog(catalog_path)
    catalog = StacCatalogManager(catalog_path)
    catalog.publish_item(BASE_MODELS_COLLECTION, _build_base_model_item("dinov3s-buildings"))
    client = FairClient(catalog_path=catalog_path)
    monkeypatch.setattr(client, "_get_backend", lambda: catalog)
    return client, catalog


@pytest.mark.parametrize(
    ("stac_api_url", "cluster", "removed"),
    [
        ("https://stac.example.com", True, ["dinov3s-buildings"]),
        ("https://stac.example.com", False, []),
        (None, True, []),
    ],
)
def test_delete_base_model_removes_the_service_only_where_one_can_exist(
    monkeypatch: pytest.MonkeyPatch, deletable_model, stac_api_url: str | None, cluster: bool, removed: list[str]
) -> None:
    client, catalog = deletable_model
    client._stac_api_url = stac_api_url
    monkeypatch.setattr(knative_module, "cluster_configured", lambda: cluster)
    deleted: list[str] = []
    monkeypatch.setattr(knative_module, "delete_knative_service", lambda name, namespace=None: deleted.append(name))

    assert client.delete_base_model("dinov3s-buildings") == ["dinov3s-buildings"]

    assert deleted == removed
    assert not catalog.item_exists(BASE_MODELS_COLLECTION, "dinov3s-buildings")


def test_delete_base_model_keeps_stac_when_the_service_delete_fails(
    monkeypatch: pytest.MonkeyPatch, deletable_model
) -> None:
    client, catalog = deletable_model
    client._stac_api_url = "https://stac.example.com"
    monkeypatch.setattr(knative_module, "cluster_configured", lambda: True)

    def unreachable(name: str, namespace: str | None = None) -> None:
        raise ApiException(status=503)

    monkeypatch.setattr(knative_module, "delete_knative_service", unreachable)

    with pytest.raises(ApiException):
        client.delete_base_model("dinov3s-buildings")

    assert catalog.item_exists(BASE_MODELS_COLLECTION, "dinov3s-buildings")


def test_cluster_configured_is_false_without_any_kubernetes_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from kubernetes import config

    def missing() -> None:
        raise config.ConfigException("no config")

    monkeypatch.setattr(config, "load_incluster_config", missing)
    monkeypatch.setattr(config, "load_kube_config", missing)

    assert knative_module.cluster_configured() is False


def test_promote_leaves_the_zenml_stage_unchanged_when_publishing_fails(monkeypatch, tmp_path) -> None:
    client = FairClient(
        stac_api_url="https://stac.example.com",
        dsn="postgresql://example",
        config_dir=str(tmp_path / "config"),
        upload_artifacts=False,
    )
    zenml_client = SimpleNamespace(list_model_versions=lambda **_: [SimpleNamespace(id="v1", number=1)])
    monkeypatch.setattr(client_module, "Client", lambda: zenml_client)
    monkeypatch.setattr(client, "_get_backend", lambda: None)
    stage_changes: list[tuple[str, int]] = []
    monkeypatch.setattr(client_module, "promote_model_version", lambda *args: stage_changes.append(args))

    def refuse(**_: Any) -> None:
        raise RuntimeError("No 'split_info' artifact found")

    monkeypatch.setattr(client_module, "publish_promoted_model", refuse)

    with pytest.raises(RuntimeError, match="split_info"):
        client.promote("demo-model", base_model_id="base", dataset_id="dataset")
    assert stage_changes == []
