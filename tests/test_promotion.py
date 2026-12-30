from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pystac
import pytest

from fair.stac.builders import build_base_model_item, build_dataset_item
from fair.stac.catalog_manager import StacCatalogManager
from fair.stac.collections import initialize_catalog
from fair.zenml.promotion import (
    archive_model_version,
    delete_model,
    delete_model_version,
    promote_model_version,
    publish_promoted_model,
)


@pytest.fixture(autouse=True)
def _skip_url_validation(monkeypatch):
    monkeypatch.setattr("fair.zenml.promotion.validate_model_asset_urls", lambda *_a, **_kw: [])


@pytest.fixture(autouse=True)
def _stub_artifact_copy(monkeypatch):
    def _fake_copy(source_uri, dest_dir, source_filename, dest_filename):
        return f"{dest_dir.rstrip('/')}/{dest_filename}"

    monkeypatch.setattr("fair.zenml.promotion._copy_artifact_to_prefix", _fake_copy)


@pytest.fixture()
def cm(tmp_path) -> StacCatalogManager:
    path = str(tmp_path / "catalog.json")
    initialize_catalog(path)
    mgr = StacCatalogManager(path)
    mgr.publish_item("base-models", _base_model_item())
    mgr.publish_item("datasets", _dataset_item())
    return mgr


def _base_model_item() -> pystac.Item:
    return build_base_model_item(
        item_id="example-unet",
        geometry={"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
        mlm_name="example-unet",
        mlm_architecture="UNet",
        mlm_tasks=["semantic-segmentation"],
        mlm_framework="pytorch",
        mlm_framework_version="2.1.0",
        mlm_input=[],
        mlm_output=[],
        mlm_hyperparameters={
            "training.epochs": 15,
            "training.batch_size": 4,
            "training.learning_rate": 0.0001,
            "inference.confidence_threshold": 0.5,
        },
        keywords=["building", "semantic-segmentation"],
        checkpoint_href="s3://weights/unet.pt",
        onnx_href="https://example.com/model.onnx",
        checkpoint_artifact_type="torch.save",
        mlm_pretrained=True,
        mlm_pretrained_source="OAM-TCD",
        source_code_href="https://github.com/example",
        source_code_entrypoint="mod:train",
        training_runtime_href="ghcr.io/hotosm/fair-unet:v1",
        inference_runtime_href="ghcr.io/hotosm/fair-unet:v1",
        title="Example UNet",
        description="UNet for building segmentation.",
        fair_metrics_spec=[{"key": "accuracy", "name": "Pixel accuracy", "higher_is_better": True}],
        providers=[{"name": "HOTOSM", "roles": ["producer"], "url": "https://www.hotosm.org"}],
    )


def _dataset_item() -> pystac.Item:
    return build_dataset_item(
        item_id="dataset-fixed-uuid",
        label_type="vector",
        label_tasks=["segmentation"],
        label_classes=[{"name": "building", "classes": ["building"]}],
        keywords=["building"],
        chips_hrefs={"image": "chips/"},
        labels_href="labels.geojson",
        title="buildings-banepa",
        description="Test dataset.",
        user_id="osm-test",
        providers=[{"name": "osm-test", "roles": ["producer"]}],
        geometry={
            "type": "Polygon",
            "coordinates": [[[85.51, 27.63], [85.53, 27.63], [85.53, 27.64], [85.51, 27.64], [85.51, 27.63]]],
        },
        bbox=[85.51, 27.63, 85.53, 27.64],
        geometry_types=["polygon"],
        gsd=0.53,
    )


_EVALUATED = {"fair/accuracy": 0.9, "fair/baseline_metrics": {"accuracy": 0.85}}
SPLIT_INFO = {
    "train_chip_names": ["OAM-386400-220000-19.tif", "OAM-386401-220000-19.tif"],
    "val_chip_names": ["OAM-386403-220000-19.tif"],
}


def _mock_mv(params: dict[str, Any] | None = None, *, weights_found: bool = True) -> tuple[MagicMock, MagicMock]:
    mv = MagicMock()
    mv.id = "fake-uuid"
    mv.run_metadata = dict(_EVALUATED)

    step = MagicMock()
    step.run_metadata = {"fair/split": {"strategy": "spatial"}}
    step.config.parameters = params or {}
    step.start_time = datetime(2024, 6, 1, 12, 0, tzinfo=UTC)
    step.end_time = datetime(2024, 6, 1, 13, 30, tzinfo=UTC)
    run = MagicMock()
    run.steps.get.return_value = step
    run.config.parameters = params or {}

    client = MagicMock()
    run_link = MagicMock()
    run_link.pipeline_run = run
    page = MagicMock()
    page.items = [run_link]
    client.list_model_version_pipeline_run_links.return_value = page

    if weights_found:
        weights_art = MagicMock()
        weights_art.uri = "s3://artifact-store/model/output/abc123"
        weights_art.id = "artifact-version-uuid-001"
        onnx_art = MagicMock()
        onnx_art.uri = "s3://artifact-store/model/output/abc123-onnx"
        onnx_art.id = "artifact-version-uuid-002"
        split_art = MagicMock()
        split_art.load.return_value = SPLIT_INFO
        artifacts = {"trained_model_artifact": weights_art, "onnx_model": onnx_art, "split_info": split_art}
        mv.get_artifact.side_effect = artifacts.get
    else:
        mv.get_artifact.return_value = None
    return mv, client


def _publish(cm: StacCatalogManager, version: int = 1, **kw: Any) -> pystac.Item:
    return publish_promoted_model(
        model_name=kw.get("model_name", "unet-finetuned-banepa"),
        version=kw.get("version", version),
        catalog_manager=kw.get("catalog_manager", cm),
        base_model_item_id=kw.get("base_model_item_id", "example-unet"),
        dataset_item_id=kw.get("dataset_item_id", "dataset-fixed-uuid"),
        user_id=kw.get("user_id", "osm-test"),
        description=kw.get("description", "Test model."),
        keywords=kw.get("keywords", ["building"]),
        geometry=kw.get("geometry"),
        title=kw.get("title"),
        providers=kw.get("providers"),
    )


@patch("fair.zenml.promotion.Client")
def test_publish_names_the_given_provider_and_falls_back_to_the_user_id(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    named = _publish(cm, providers=[{"name": "mapper", "roles": ["producer"]}])
    assert named.properties["providers"] == [{"name": "mapper", "roles": ["producer"]}]

    mv.id = "fake-uuid-v2"
    unnamed = _publish(cm, version=2)
    assert unnamed.properties["providers"] == [{"name": "osm-test", "roles": ["producer"]}]


@patch("fair.zenml.promotion.Client")
def test_promote_sets_stage(mock_cls):
    mv = MagicMock()
    mock_cls.return_value.get_model_version.return_value = mv
    promote_model_version("model", 3)
    mv.set_stage.assert_called_once()


@patch("fair.zenml.promotion.Client")
def test_publish_and_deprecate_previous(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    v1 = _publish(cm, version=1)
    assert v1.id == "fake-uuid"
    assert v1.properties["mlm:architecture"] == "UNet"

    mv2, client2 = _mock_mv({"epochs": 2})
    mv2.id = "fake-uuid-v2"
    mv2.run_metadata = dict(_EVALUATED)
    mock_cls.return_value = client2
    client2.get_model_version.return_value = mv2
    _publish(cm, version=2)
    deprecated = cm.get_item("local-models", "fake-uuid")
    assert deprecated.properties["deprecated"] is True
    latest_links = [lnk for lnk in deprecated.links if lnk.rel == "latest-version"]
    assert len(latest_links) == 0
    successor_links = [lnk for lnk in deprecated.links if lnk.rel == "successor-version"]
    assert len(successor_links) == 1


@patch("fair.zenml.promotion.Client")
def test_publish_uses_path_strategy_override(mock_cls, cm, monkeypatch):
    """Subclass of LocalModelStoragePaths relocates the artifact layout."""
    from fair.utils.storage import LocalModelStoragePaths

    class CustomPaths(LocalModelStoragePaths):
        CHECKPOINT_SUBDIR = "weights"
        MODEL_SUBDIR = "onnx"

    captured: list[str] = []

    def _capture_copy(source_uri, dest_dir, source_filename, dest_filename):
        captured.append(dest_dir)
        return f"{dest_dir}/{dest_filename}"

    monkeypatch.setattr("fair.zenml.promotion._copy_artifact_to_prefix", _capture_copy)

    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    publish_promoted_model(
        model_name="unet-finetuned-banepa",
        version=1,
        catalog_manager=cm,
        base_model_item_id="example-unet",
        dataset_item_id="dataset-fixed-uuid",
        user_id="osm-test",
        description="Test",
        # prefix=None -> local-temp branch; subdir overrides still apply.
        paths=CustomPaths,
    )

    # Both subdir overrides made it through.
    assert any(d.endswith("/weights") for d in captured)
    assert any(d.endswith("/onnx") for d in captured)


@patch("fair.zenml.promotion.Client")
def test_publish_inherits_fair_pinned_from_previous_version(mock_cls, cm):
    """Retraining a pinned model -> new version is also pinned automatically."""
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    v1 = _publish(cm, version=1)
    # Admin pins v1 via set-property (mimic backend pin action).
    v1.properties["fair:pinned"] = True
    cm.publish_item("local-models", v1)

    mv2, client2 = _mock_mv({"epochs": 2})
    mv2.id = "fake-uuid-v2"
    mv2.run_metadata = dict(_EVALUATED)
    mock_cls.return_value = client2
    client2.get_model_version.return_value = mv2
    v2 = _publish(cm, version=2)

    assert v2.properties.get("fair:pinned") is True


@patch("fair.zenml.promotion.Client")
def test_publish_does_not_inherit_pin_when_previous_was_unpinned(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    _publish(cm, version=1)  # not pinned

    mv2, client2 = _mock_mv({"epochs": 2})
    mv2.id = "fake-uuid-v2"
    mv2.run_metadata = dict(_EVALUATED)
    mock_cls.return_value = client2
    client2.get_model_version.return_value = mv2
    v2 = _publish(cm, version=2)

    assert "fair:pinned" not in v2.properties


@patch("fair.zenml.promotion.Client")
def test_publish_keywords_are_additively_merged(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    item = _publish(cm, version=1, keywords=["building", "high-resolution"])
    kw = item.properties["keywords"]
    assert "semantic-segmentation" in kw
    assert "high-resolution" in kw
    assert kw.count("building") == 1


@patch("fair.zenml.promotion.Client")
def test_publish_takes_the_output_geometry_from_the_base_model_not_the_labels(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    base = _base_model_item()
    base.properties["keywords"] = ["tree", "object-detection", "polygon"]
    cm.publish_item("base-models", base)
    points = _dataset_item()
    points.properties["keywords"] = ["tree", "point"]
    cm.publish_item("datasets", points)

    item = _publish(cm, version=1, keywords=[])

    assert item.properties["keywords"] == ["tree", "object-detection", "polygon"]


@patch("fair.zenml.promotion.Client")
def test_publish_carries_the_base_model_category(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    base = _base_model_item()
    base.properties["fair:category"] = "trees"
    cm.publish_item("base-models", base)

    item = _publish(cm, version=1)

    assert item.properties["fair:category"] == "trees"


@patch("fair.zenml.promotion.Client")
def test_publish_title_override(mock_cls, cm):
    """Caller-provided `title` replaces the auto `"{name} v{N}"` default."""
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    item = _publish(cm, version=1, title="Banepa buildings, March retrain")
    assert item.properties["title"] == "Banepa buildings, March retrain"
    # mlm:name must NOT change just because title is overridden.
    assert item.properties["mlm:name"] == "unet-finetuned-banepa"
    assert item.properties["version"] == "1"


@patch("fair.zenml.promotion.Client")
def test_publish_describes_an_undescribed_model_by_its_base_model(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    base_title = cm.get_item("base-models", "example-unet").properties["title"]

    item = _publish(cm, version=1, description="")

    assert item.properties["description"] == f"unet-finetuned-banepa, fine-tuned from {base_title}"


@patch("fair.zenml.promotion.Client")
def test_publish_keeps_mlm_name_stable_across_versions(mock_cls, cm):
    """Two promotes of the same model_name -> same mlm:name, distinct ids."""
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    v1 = _publish(cm, version=1)
    v1_id = v1.id  # capture before re-publish potentially mutates the object
    v1_mlm_name = v1.properties["mlm:name"]
    v1_version = v1.properties["version"]
    v1_title = v1.properties["title"]

    mv2, client2 = _mock_mv({"epochs": 2})
    mv2.id = "fake-uuid-v2"
    mv2.run_metadata = dict(_EVALUATED)
    mock_cls.return_value = client2
    client2.get_model_version.return_value = mv2
    v2 = _publish(cm, version=2)

    assert v1_id != v2.id
    assert v1_mlm_name == v2.properties["mlm:name"] == "unet-finetuned-banepa"
    assert v1_version == "1"
    assert v2.properties["version"] == "2"
    assert v1_title == "unet-finetuned-banepa v1"
    assert v2.properties["title"] == "unet-finetuned-banepa v2"
    assert v2.properties["deprecated"] is False
    refetched_v1 = cm.get_item("local-models", v1_id)
    assert refetched_v1.properties["deprecated"] is True
    assert refetched_v1.properties["mlm:name"] == "unet-finetuned-banepa"


@patch("fair.zenml.promotion.Client")
def test_publish_stores_training_timing(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    assert "fair:training_started_at" in item.properties
    assert "fair:training_ended_at" in item.properties


@patch("fair.zenml.promotion.Client")
def test_publish_uses_wall_time_for_duration(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mv.run_metadata = {**_EVALUATED, "fair/training_wall_seconds": 42.5}
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    assert item.properties["fair:training_duration_seconds"] == 42.5


@patch("fair.zenml.promotion.Client")
def test_publish_stores_fair_metrics(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mv.run_metadata = {
        "fair/accuracy": 0.95,
        "fair/mean_iou": 0.80,
        "fair/baseline_metrics": {"accuracy": 0.9, "mean_iou": 0.75},
        "other_key": "ignored",
    }
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    assert item.properties["fair:metrics"] == {"accuracy": 0.95, "mean_iou": 0.80}
    assert "fair:accuracy" not in item.properties
    assert "other_key" not in item.properties


@patch("fair.zenml.promotion.Client")
def test_publish_stores_baseline_metrics_beside_fair_metrics(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mv.run_metadata = {**_EVALUATED, "fair/baseline_metrics": {"accuracy": 0.85}}
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    assert item.properties["fair:metrics"] == {"accuracy": 0.9}
    assert item.properties["fair:baseline_metrics"] == {"accuracy": 0.85}


@patch("fair.zenml.promotion.Client")
def test_publish_stores_metric_intervals(mock_cls, cm):
    intervals = {"method": "block jackknife", "blocks": 4, "metrics": {"accuracy": [0.8, 0.95]}}
    mv, client = _mock_mv({"epochs": 1})
    mv.run_metadata = {**_EVALUATED, "fair/baseline_metrics": {"accuracy": 0.85}, "fair/metric_intervals": intervals}
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    assert item.properties["fair:metrics_interval"] == intervals
    assert item.properties["fair:metrics"] == {"accuracy": 0.9}


@patch("fair.zenml.promotion._upload_model_artifacts")
@patch("fair.zenml.promotion.Client")
def test_publish_fails_before_uploading_when_baseline_metrics_are_not_logged(mock_cls, mock_upload, cm):
    mv, client = _mock_mv({"epochs": 1})
    mv.run_metadata = {"fair/accuracy": 0.9}
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    with pytest.raises(RuntimeError, match="No baseline metrics logged"):
        _publish(cm)
    mock_upload.assert_not_called()


@patch("fair.zenml.promotion._upload_model_artifacts")
@patch("fair.zenml.promotion.Client")
def test_publish_fails_before_uploading_when_a_baseline_metric_is_missing(mock_cls, mock_upload, cm):
    mv, client = _mock_mv({"epochs": 1})
    mv.run_metadata = {**_EVALUATED, "fair/baseline_metrics": {"mean_iou": 0.8}}
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    with pytest.raises(RuntimeError, match="Baseline metrics do not match"):
        _publish(cm)
    mock_upload.assert_not_called()


@patch("fair.zenml.promotion._upload_model_artifacts")
@patch("fair.zenml.promotion.Client")
def test_publish_fails_before_uploading_when_a_declared_metric_is_missing(mock_cls, mock_upload, cm):
    mv, client = _mock_mv({"epochs": 1})
    mv.run_metadata = {"fair/mean_iou": 0.8}
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    with pytest.raises(RuntimeError, match="Missing declared metric: accuracy"):
        _publish(cm)
    mock_upload.assert_not_called()


@patch("fair.zenml.promotion.Client")
def test_publish_stores_artifact_metadata(mock_cls, cm):
    """Checkpoint and model assets must carry materialized hrefs and the ZenML artifact version ID."""
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    checkpoint = item.assets["checkpoint"]
    assert checkpoint.href.endswith(".pt")
    assert checkpoint.extra_fields["zenml:artifact_version_id"] == "artifact-version-uuid-001"
    onnx = item.assets["model"]
    assert onnx.href.endswith(".onnx")
    assert onnx.extra_fields["zenml:artifact_version_id"] == "artifact-version-uuid-001"


@patch("fair.zenml.promotion.Client")
def test_publish_stores_training_metrics_asset(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 2})
    mv.run_metadata = {
        **_EVALUATED,
        "fair/loss_history": {"train_loss": [0.5, 0.3], "val_loss": [0.6, 0.4]},
    }
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    assert "training-metrics" in item.assets
    asset = item.assets["training-metrics"]
    assert asset.media_type == "application/json"
    assert asset.href.endswith(".json")


@patch("fair.zenml.promotion.Client")
def test_publish_stores_the_split_areas_as_geojson(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    asset = item.assets["splits"]
    areas = json.loads(Path(asset.href).read_text())
    assert asset.media_type == "application/geo+json"
    assert [feature["properties"]["ml-aoi:split"] for feature in areas["features"]] == ["train", "validate"]


def _log_split_on_split_step(client: MagicMock, logged: Any) -> None:
    run = client.list_model_version_pipeline_run_links.return_value.items[0].pipeline_run
    split_step = MagicMock()
    split_step.run_metadata = {"fair/split": logged}
    run.steps.get.side_effect = {"split_dataset": split_step, "train_model": run.steps.get.return_value}.get


@patch("fair.zenml.promotion.Client")
def test_publish_reads_fair_split_from_the_split_step_without_chip_names_or_areas(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    areas = {"train": {"type": "Point", "coordinates": [0, 0]}}
    _log_split_on_split_step(client, {"strategy": "spatial", "val_count": 1, "split_areas": areas, **SPLIT_INFO})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    assert item.properties["fair:split"] == {"strategy": "spatial", "val_count": 1}


@patch("fair.zenml.promotion.Client")
def test_publish_takes_gsd_from_the_training_dataset(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    assert item.properties["gsd"] == 0.53


@patch("fair.zenml.promotion.Client")
def test_publish_refuses_fair_split_that_is_not_a_dict(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    _log_split_on_split_step(client, "spatial")
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    with pytest.raises(TypeError, match="not a dict"):
        _publish(cm, version=1)


@patch("fair.zenml.promotion.Client")
def test_publish_refuses_a_split_step_that_logged_no_fair_split(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    run = client.list_model_version_pipeline_run_links.return_value.items[0].pipeline_run
    run.steps.get.return_value.run_metadata = {}
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    with pytest.raises(RuntimeError, match="without logging fair/split"):
        _publish(cm, version=1)


@patch("fair.zenml.promotion.Client")
def test_publish_refuses_a_run_without_split_info(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    artifacts = {name: mv.get_artifact(name) for name in ("trained_model_artifact", "onnx_model")}
    mv.get_artifact.side_effect = artifacts.get
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    with pytest.raises(RuntimeError, match="No 'split_info' artifact"):
        _publish(cm, version=1)


def _with_tuned_params(mv: MagicMock, tuned: dict[str, Any]) -> None:
    artifacts = {name: mv.get_artifact(name) for name in ("trained_model_artifact", "onnx_model", "split_info")}
    tuned_art = MagicMock()
    tuned_art.load.return_value = tuned
    mv.get_artifact.side_effect = {**artifacts, "recommended_inference_params": tuned_art}.get


@patch("fair.zenml.promotion.Client")
def test_publish_writes_recommended_inference_params_over_the_base_defaults(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    _with_tuned_params(mv, {"confidence_threshold": 0.42})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    assert item.properties["mlm:hyperparameters"]["inference.confidence_threshold"] == 0.42


@patch("fair.zenml.promotion.Client")
def test_publish_refuses_recommended_inference_params_the_base_model_does_not_declare(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    _with_tuned_params(mv, {"flow_steps": 24})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    with pytest.raises(RuntimeError, match="'flow_steps'"):
        _publish(cm, version=1)


@patch("fair.zenml.promotion.Client")
def test_publish_refuses_recommended_inference_params_outside_the_spec_range(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    _with_tuned_params(mv, {"confidence_threshold": 1.5})
    base = _base_model_item()
    base.properties["fair:hyperparameters_spec"] = [
        {"key": "confidence_threshold", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0}
    ]
    cm.publish_item("base-models", base)
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    with pytest.raises(RuntimeError, match="fair:hyperparameters_spec"):
        _publish(cm, version=1)


@patch("fair.zenml.promotion.Client")
def test_publish_keeps_the_base_inference_defaults_without_recommended_inference_params(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    assert item.properties["mlm:hyperparameters"]["inference.confidence_threshold"] == 0.5


@patch("fair.zenml.promotion.Client")
def test_publish_omits_training_metrics_when_absent(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    item = _publish(cm, version=1)
    assert "training-metrics" not in item.assets


@patch("fair.zenml.promotion.Client")
def test_missing_weights_raises(mock_cls, cm):
    mv, client = _mock_mv(weights_found=False)
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    with pytest.raises(RuntimeError, match="No 'trained_model_artifact' artifact"):
        _publish(cm)


@patch("fair.zenml.promotion.Client")
def test_archive(mock_cls, cm):
    mv, client = _mock_mv()
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    _publish(cm, version=1)

    mv2 = MagicMock()
    mv2.id = "fake-uuid"
    mock_cls.return_value.get_model_version.return_value = mv2
    result = archive_model_version("unet-finetuned-banepa", 1, cm)
    assert result.properties["deprecated"] is True
    mv2.set_stage.assert_called_once()


@patch("fair.zenml.promotion.Client")
def test_archive_missing_raises(mock_cls, cm):
    mock_cls.return_value.get_model_version.return_value = MagicMock()
    with pytest.raises(KeyError):
        archive_model_version("nope", 99, cm)


@patch("fair.zenml.promotion.Client")
def test_delete_version(mock_cls, cm):
    mv, client = _mock_mv()
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    _publish(cm, version=1)

    mv2 = MagicMock()
    mv2.id = "fake-uuid"
    mock_cls.return_value.get_model_version.return_value = mv2
    delete_model_version("unet-finetuned-banepa", 1, cm)
    with pytest.raises(KeyError):
        cm.get_item("local-models", "fake-uuid")


@patch("fair.zenml.promotion.Client")
def test_duplicate_promotion_returns_existing(mock_cls, cm):
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    first = _publish(cm, version=1)
    second = _publish(cm, version=1)
    assert second.id == first.id


@patch("fair.zenml.promotion.Client")
def test_delete_model(mock_cls, cm):
    mv, client = _mock_mv()
    mock_cls.return_value = client
    client.get_model_version.return_value = mv
    _publish(cm, version=1)

    mv2, client2 = _mock_mv()
    mv2.id = "fake-uuid-v2"
    mv2.run_metadata = dict(_EVALUATED)
    mock_cls.return_value = client2
    client2.get_model_version.return_value = mv2
    _publish(cm, version=2)

    delete_model("unet-finetuned-banepa", cm)
    remaining = [i for i in cm.list_items("local-models") if i.properties.get("mlm:name") == "unet-finetuned-banepa"]
    assert len(remaining) == 0
    mock_cls.return_value.delete_model.assert_called_once_with("unet-finetuned-banepa")


@patch("fair.zenml.promotion.Client")
def test_publish_previews_the_local_model_on_its_dataset_pre_and_post_imagery(mock_cls, tmp_path):
    base = _base_model_item()
    base.properties["fair:preview"] = {
        "center": [0.5, 0.5],
        "zoom": {"recommended": 18},
        "imagery": {"url": "https://base-post/{z}/{x}/{y}", "type": "tms"},
        "pre_imagery": {"url": "https://base-pre/{z}/{x}/{y}", "type": "tms"},
    }
    dataset = _dataset_item()
    dataset.properties["fair:source_imagery"] = "https://area-post/{z}/{x}/{y}"
    dataset.add_link(pystac.Link(rel="source", target="https://area-pre/{z}/{x}/{y}", title="Imagery for input pre"))
    initialize_catalog(str(tmp_path / "catalog.json"))
    catalog = StacCatalogManager(str(tmp_path / "catalog.json"))
    catalog.publish_item("base-models", base)
    catalog.publish_item("datasets", dataset)
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    preview = _publish(catalog, version=1).properties["fair:preview"]

    assert preview["imagery"]["url"] == "https://area-post/{z}/{x}/{y}"
    assert preview["pre_imagery"]["url"] == "https://area-pre/{z}/{x}/{y}"


class _ApiCatalog(StacCatalogManager):
    """Returns items as a STAC API does: parsed from JSON, with a root link to the API."""

    def get_item(self, collection_id: str, item_id: str) -> pystac.Item:
        item = super().get_item(collection_id, item_id).to_dict()
        item["links"] = [link for link in item["links"] if link["rel"] != "root"]
        item["links"].append({"rel": "root", "href": "http://127.0.0.1:9/stac/", "type": "application/json"})
        return pystac.Item.from_dict(item)


@patch("fair.zenml.promotion.Client")
def test_publish_reads_the_dataset_pre_imagery_without_fetching_the_catalog_root(mock_cls, tmp_path):
    base = _base_model_item()
    base.properties["fair:preview"] = {
        "center": [0.5, 0.5],
        "zoom": {"recommended": 18},
        "imagery": {"url": "https://base-post/{z}/{x}/{y}", "type": "tms"},
        "pre_imagery": {"url": "https://base-pre/{z}/{x}/{y}", "type": "tms"},
    }
    dataset = _dataset_item()
    dataset.properties["fair:source_imagery"] = "https://area-post/{z}/{x}/{y}"
    dataset.add_link(pystac.Link(rel="source", target="https://area-pre/{z}/{x}/{y}", title="Imagery for input pre"))
    initialize_catalog(str(tmp_path / "catalog.json"))
    catalog = _ApiCatalog(str(tmp_path / "catalog.json"))
    catalog.publish_item("base-models", base)
    catalog.publish_item("datasets", dataset)
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    preview = _publish(catalog, version=1).properties["fair:preview"]

    assert preview["pre_imagery"]["url"] == "https://area-pre/{z}/{x}/{y}"


@patch("fair.zenml.promotion.Client")
def test_publish_keeps_the_base_pre_imagery_when_the_dataset_has_no_post_imagery(mock_cls, tmp_path):
    base = _base_model_item()
    base.properties["fair:preview"] = {
        "center": [0.5, 0.5],
        "zoom": {"recommended": 18},
        "imagery": {"url": "https://base-post/{z}/{x}/{y}", "type": "tms"},
        "pre_imagery": {"url": "https://base-pre/{z}/{x}/{y}", "type": "tms"},
    }
    dataset = _dataset_item()
    dataset.add_link(pystac.Link(rel="source", target="https://area-pre/{z}/{x}/{y}", title="Imagery for input pre"))
    initialize_catalog(str(tmp_path / "catalog.json"))
    catalog = StacCatalogManager(str(tmp_path / "catalog.json"))
    catalog.publish_item("base-models", base)
    catalog.publish_item("datasets", dataset)
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    preview = _publish(catalog, version=1).properties["fair:preview"]

    assert preview["imagery"]["url"] == "https://base-post/{z}/{x}/{y}"
    assert preview["pre_imagery"]["url"] == "https://base-pre/{z}/{x}/{y}"


@patch("fair.zenml.promotion.Client")
def test_publish_adds_no_pre_imagery_for_a_single_input_model(mock_cls, tmp_path):
    dataset = _dataset_item()
    dataset.properties["fair:source_imagery"] = "https://area-post/{z}/{x}/{y}"
    base = _base_model_item()
    base.properties["fair:preview"] = {
        "center": [0.5, 0.5],
        "zoom": {"recommended": 18},
        "imagery": {"url": "https://base-post/{z}/{x}/{y}", "type": "tms"},
    }
    initialize_catalog(str(tmp_path / "catalog.json"))
    catalog = StacCatalogManager(str(tmp_path / "catalog.json"))
    catalog.publish_item("base-models", base)
    catalog.publish_item("datasets", dataset)
    mv, client = _mock_mv({"epochs": 1})
    mock_cls.return_value = client
    client.get_model_version.return_value = mv

    preview = _publish(catalog, version=1).properties["fair:preview"]

    assert preview["imagery"]["url"] == "https://area-post/{z}/{x}/{y}"
    assert "pre_imagery" not in preview
