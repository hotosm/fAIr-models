import logging
from typing import Annotated, Any

import pystac
from annotated_types import Ge
from zenml.client import Client
from zenml.enums import ModelStages

from fair.datasets import PRE_INPUT
from fair.stac.backend import StacBackend
from fair.stac.builders import build_local_model_item
from fair.stac.constants import BASE_MODELS_COLLECTION, DATASETS_COLLECTION, LOCAL_MODELS_COLLECTION
from fair.stac.inputs import input_imagery_title
from fair.stac.splits import split_areas
from fair.stac.validators import (
    geometry_keywords,
    validate_hyperparameters,
    validate_item,
    validate_metrics_against_spec,
    validate_model_asset_urls,
)
from fair.stac.versioning import deprecate_and_link_successor, find_previous_active_item
from fair.utils.data import mirror, s3_uri_to_http_url, upload_storage_options
from fair.utils.storage import LocalModelStoragePaths
from fair.zenml.materializers import ONNX_FILENAME as _FAIR_ONNX_FILENAME
from fair.zenml.metrics import (
    read_baseline_metrics,
    read_fair_metrics,
    read_loss_history,
    read_metric_intervals,
    read_training_wall_time,
)

log = logging.getLogger(__name__)


# Public API


def promote_model_version(model_name: str, version: Annotated[int, Ge(1)]) -> None:
    # ZenML auto-archives previous production version
    client = Client()
    mv = client.get_model_version(model_name, version)
    mv.set_stage(ModelStages.PRODUCTION, force=True)
    log.info("ZenML: %s v%d -> production", model_name, version)


# Source filenames for the artifacts we promote.
# Source: zenml/integrations/pytorch/materializers/pytorch_module_materializer.py
_CHECKPOINT_SOURCE_FILENAME = "checkpoint.pt"
_CHECKPOINT_DEST_FILENAME = "weights.pt"

# onnx_model: written by our own ONNXMaterializer (fair.zenml.materializers).
_ONNX_SOURCE_FILENAME = _FAIR_ONNX_FILENAME
_ONNX_DEST_FILENAME = _FAIR_ONNX_FILENAME


def _copy_artifact_to_prefix(
    source_uri: str,
    dest_dir: str,
    source_filename: str,
    dest_filename: str,
) -> str:

    from upath import UPath

    src = UPath(source_uri)
    dst = UPath(dest_dir) / dest_filename

    if src.is_file():
        mirror(source_uri, str(dst))
        return str(dst)

    if not src.is_dir():
        raise RuntimeError(f"Artifact URI is neither file nor directory: {source_uri}")

    matches = [f for f in src.rglob("*") if f.is_file() and f.name == source_filename]
    if len(matches) != 1:
        all_files = sorted(f.name for f in src.rglob("*") if f.is_file())
        raise RuntimeError(
            f"Expected exactly one file named {source_filename!r} in {source_uri}; "
            f"found {len(matches)} (all files: {all_files})"
        )

    mirror(str(matches[0]), str(dst))
    return str(dst)


def _upload_model_artifacts(
    weights_art: Any,
    onnx_art: Any,
    item_id: str,
    prefix: str | None,
    paths: type[LocalModelStoragePaths],
) -> tuple[str, str]:
    # Promote trained-model artifacts by copying ZenML-store URIs to the
    # stable local-models layout (default: `LocalModelStoragePaths`).
    # `paths` is a class type so callers can subclass to override the
    # scheme without forking this function.
    import tempfile
    from pathlib import Path

    if prefix is None:
        local_root = Path(tempfile.mkdtemp(prefix=f"fair-local-{item_id}-"))
        checkpoint_dir = local_root / paths.CHECKPOINT_SUBDIR
        onnx_dir = local_root / paths.MODEL_SUBDIR
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        onnx_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = _copy_artifact_to_prefix(
            weights_art.uri, str(checkpoint_dir), _CHECKPOINT_SOURCE_FILENAME, _CHECKPOINT_DEST_FILENAME
        )
        onnx_path = _copy_artifact_to_prefix(onnx_art.uri, str(onnx_dir), _ONNX_SOURCE_FILENAME, _ONNX_DEST_FILENAME)
        return checkpoint_path, onnx_path

    checkpoint_dir = paths.checkpoint_dir(prefix, item_id)
    onnx_dir = paths.model_dir(prefix, item_id)
    checkpoint_dest = _copy_artifact_to_prefix(
        weights_art.uri, checkpoint_dir, _CHECKPOINT_SOURCE_FILENAME, _CHECKPOINT_DEST_FILENAME
    )
    onnx_dest = _copy_artifact_to_prefix(onnx_art.uri, onnx_dir, _ONNX_SOURCE_FILENAME, _ONNX_DEST_FILENAME)
    return s3_uri_to_http_url(checkpoint_dest), s3_uri_to_http_url(onnx_dest)


def _upload_splits(areas: dict[str, Any], item_id: str, prefix: str | None, paths: type[LocalModelStoragePaths]) -> str:
    import json
    import tempfile
    from pathlib import Path

    from upath import UPath

    payload = json.dumps(areas, separators=(",", ":"))
    if prefix is None:
        local = Path(tempfile.mkdtemp()) / f"{item_id}-splits.geojson"
        local.write_text(payload)
        return str(local)

    dest = paths.splits_file(prefix, item_id)
    log.info("Uploading split areas -> %s", dest)
    UPath(dest, **upload_storage_options()).write_text(payload)
    return s3_uri_to_http_url(dest)


def _upload_training_metrics(
    loss_history: dict[str, list[float]],
    item_id: str,
    prefix: str | None,
    paths: type[LocalModelStoragePaths],
) -> str | None:
    import json
    import tempfile
    from pathlib import Path

    from upath import UPath

    payload = json.dumps(
        {"epochs": list(range(1, len(loss_history["train_loss"]) + 1)), **loss_history},
        separators=(",", ":"),
    )

    if prefix is None:
        local = Path(tempfile.mkdtemp()) / f"{item_id}-training-metrics.json"
        local.write_text(payload)
        return str(local)

    dest = paths.metrics_file(prefix, item_id)
    log.info("Uploading training metrics -> %s", dest)
    UPath(dest, **upload_storage_options()).write_text(payload)
    return s3_uri_to_http_url(dest)


def publish_promoted_model(
    model_name: str,
    version: Annotated[int, Ge(1)],
    catalog_manager: StacBackend,
    base_model_item_id: str,
    dataset_item_id: str,
    user_id: str,
    description: str,
    *,
    title: str | None = None,
    artifact_store_prefix: str | None = None,
    keywords: list[str] | None = None,
    geometry: dict[str, Any] | None = None,
    thumbnail_href: str | None = None,
    paths: type[LocalModelStoragePaths] | None = None,
    providers: list[dict[str, Any]] | None = None,
) -> pystac.Item:
    paths_cls = paths if paths is not None else LocalModelStoragePaths
    client = Client()
    mv = client.get_model_version(model_name, version)

    # Item ID is the ZenML model version UUID: stable, unique, length-independent
    new_item_id = str(mv.id)

    if catalog_manager.item_exists(LOCAL_MODELS_COLLECTION, new_item_id):
        log.warning("%s v%d already promoted as STAC item %s; skipping", model_name, version, new_item_id)
        return catalog_manager.get_item(LOCAL_MODELS_COLLECTION, new_item_id)

    # Extract tunable hyperparams from the training run, exclude infra-level keys
    _INFRA_KEYS = {
        "base_model_weights",
        "dataset_chips",
        "dataset_labels",
        "num_classes",
        "model_name",
        "base_model_id",
        "dataset_id",
        "class_names",
    }
    hyperparams: dict[str, Any] = {}
    training_started_at: str | None = None
    training_ended_at: str | None = None
    training_duration_seconds: float | None = None
    logged_split: dict[str, Any] = {}
    run_links = client.list_model_version_pipeline_run_links(model_version_id=mv.id)
    if not run_links.items:
        log.warning(
            "No pipeline run links found for %s v%d; training metadata will be empty",
            model_name,
            version,
        )
    if run_links.items:
        run = run_links.items[0].pipeline_run
        if split_step := run.steps.get("split_dataset"):
            if "fair/split" not in split_step.run_metadata:
                raise RuntimeError("split_dataset ran without logging fair/split metadata")
            split_metadata = split_step.run_metadata["fair/split"]
            if not isinstance(split_metadata, dict):
                raise TypeError(f"split_dataset logged fair/split as {type(split_metadata).__name__}, not a dict")
            logged_split = split_metadata
        step = run.steps.get("train_model")
        raw_params: dict[str, Any] | None = step.config.parameters if step else run.config.parameters
        hyperparams = (raw_params or {}).get("hyperparameters", {})
        if not hyperparams:
            hyperparams = {k: v for k, v in (raw_params or {}).items() if k not in _INFRA_KEYS}
        if step and step.start_time is not None:
            training_started_at = step.start_time.isoformat()
            if step.end_time is not None:
                training_ended_at = step.end_time.isoformat()

    raw_meta = dict(mv.run_metadata or {})
    wall_time = read_training_wall_time(raw_meta)
    if wall_time is not None:
        training_duration_seconds = wall_time
    metrics = read_fair_metrics(raw_meta)
    baseline_metrics = read_baseline_metrics(raw_meta)
    metric_intervals = read_metric_intervals(raw_meta)
    loss_history = read_loss_history(raw_meta)
    # The splits asset holds the areas, so chip lists and geometries stay off the item.
    split_info = {
        key: value for key, value in logged_split.items() if not key.endswith("_chip_names") and key != "split_areas"
    }

    base_model_item = catalog_manager.get_item(BASE_MODELS_COLLECTION, base_model_item_id)
    base_title = base_model_item.properties["title"]
    description = description or f"{model_name}, fine-tuned from {base_title}"
    if errs := validate_metrics_against_spec(metrics or {}, base_model_item):
        msg = f"Evaluation metrics do not match the base model's fair:metrics_spec: {errs}"
        raise RuntimeError(msg)
    if baseline_metrics is None:
        msg = f"No baseline metrics logged for {model_name} v{version}; evaluate_model must call log_baseline_metrics"
        raise RuntimeError(msg)
    if errs := validate_metrics_against_spec(baseline_metrics, base_model_item):
        msg = f"Baseline metrics do not match the base model's fair:metrics_spec: {errs}"
        raise RuntimeError(msg)

    weights_art = mv.get_artifact("trained_model_artifact")
    if weights_art is None:
        msg = f"No 'trained_model_artifact' artifact found for {model_name} v{version}"
        raise RuntimeError(msg)
    onnx_art = mv.get_artifact("onnx_model")
    if onnx_art is None:
        msg = f"No 'onnx_model' artifact found for {model_name} v{version}"
        raise RuntimeError(msg)
    split_art = mv.get_artifact("split_info")
    if split_art is None:
        msg = (
            f"No 'split_info' artifact found for {model_name} v{version}; "
            "retrain it with a pipeline whose split_dataset step returns split_info"
        )
        raise RuntimeError(msg)
    areas = split_areas(split_art.load())
    artifact_version_id = str(weights_art.id)

    checkpoint_href, onnx_href = _upload_model_artifacts(
        weights_art=weights_art,
        onnx_art=onnx_art,
        item_id=new_item_id,
        prefix=artifact_store_prefix,
        paths=paths_cls,
    )

    training_metrics_href: str | None = None
    if loss_history:
        training_metrics_href = _upload_training_metrics(loss_history, new_item_id, artifact_store_prefix, paths_cls)

    splits_href = _upload_splits(areas, new_item_id, artifact_store_prefix, paths_cls)

    base_hyperparams = base_model_item.properties.get("mlm:hyperparameters", {}) or {}
    training_hyperparams = {
        k if k.startswith(("training.", "inference.")) else f"training.{k}": v for k, v in hyperparams.items()
    }
    inference_defaults = {k: v for k, v in base_hyperparams.items() if k.startswith("inference.")}
    tuned_art = mv.get_artifact("recommended_inference_params")
    if tuned_art is not None:
        tuned = tuned_art.load()
        if errs := validate_hyperparameters(tuned, base_model_item):
            msg = f"recommended_inference_params do not match the base model's fair:hyperparameters_spec: {errs}"
            raise RuntimeError(msg)
        for key, value in tuned.items():
            if f"inference.{key}" not in inference_defaults:
                msg = f"recommended_inference_params key '{key}' is not an inference.* hyperparameter of the base model"
                raise RuntimeError(msg)
            inference_defaults[f"inference.{key}"] = value
    hyperparams = {**inference_defaults, **training_hyperparams}

    # Geometry: prefer caller-provided, fallback to dataset item geometry
    dataset_item = catalog_manager.get_item(DATASETS_COLLECTION, dataset_item_id)
    dataset_title: str = dataset_item.properties.get("title", dataset_item_id)
    dataset_source_imagery: str | None = dataset_item.properties.get("fair:source_imagery")
    dataset_pre_imagery = next(
        (
            link.get_href(transform_href=False)
            for link in dataset_item.get_links("source")
            if link.title == input_imagery_title(PRE_INPUT)
        ),
        None,
    )
    resolved_geometry = geometry
    if resolved_geometry is None:
        resolved_geometry = dataset_item.geometry
        labeled_chip_count: int | None = dataset_item.properties.get("fair:chip_count")
    else:
        labeled_chip_count = None

    # Keywords are additive
    auto_kw: list[str] = []
    auto_kw.extend(base_model_item.properties.get("keywords") or [])
    # Geometry keywords name the output shape, which the base model sets, not the dataset's labels.
    auto_kw.extend(k for k in dataset_item.properties.get("keywords") or [] if k not in geometry_keywords())
    auto_kw.extend(keywords or [])
    seen: set[str] = set()
    kw = [k for k in auto_kw if k and not (k in seen or seen.add(k))]

    base_model_href = catalog_manager.item_href(BASE_MODELS_COLLECTION, base_model_item_id)
    dataset_href = catalog_manager.item_href(DATASETS_COLLECTION, dataset_item_id)
    self_href = catalog_manager.item_href(LOCAL_MODELS_COLLECTION, new_item_id)

    prev_item = find_previous_active_item(
        catalog_manager,
        LOCAL_MODELS_COLLECTION,
        "mlm:name",
        model_name,
        new_item_id,
    )
    predecessor_href = catalog_manager.item_href(LOCAL_MODELS_COLLECTION, prev_item.id) if prev_item else None

    title = title or f"{model_name} v{version}"

    if providers is None:
        providers = [{"name": user_id, "roles": ["producer"]}]

    item = build_local_model_item(
        base_model_item=base_model_item,
        item_id=new_item_id,
        checkpoint_href=checkpoint_href,
        onnx_href=onnx_href,
        mlm_hyperparameters=hyperparams,
        keywords=kw,
        base_model_href=base_model_href,
        dataset_href=dataset_href,
        version=str(version),
        title=title,
        description=description,
        user_id=user_id,
        providers=providers,
        mlm_name=model_name,
        geometry=resolved_geometry,
        metrics=metrics,
        baseline_metrics=baseline_metrics,
        metric_intervals=metric_intervals,
        labeled_chip_count=labeled_chip_count,
        thumbnail_href=thumbnail_href,
        predecessor_version_href=predecessor_href,
        self_href=self_href,
        zenml_artifact_version_id=artifact_version_id,
        training_started_at=training_started_at,
        training_ended_at=training_ended_at,
        training_duration_seconds=training_duration_seconds,
        base_model_id=base_model_item_id,
        dataset_id=dataset_item_id,
        dataset_title=dataset_title,
        split_info=split_info,
        training_metrics_href=training_metrics_href,
        source_imagery=dataset_source_imagery,
        pre_source_imagery=dataset_pre_imagery,
        splits_href=splits_href,
        gsd=dataset_item.properties.get("gsd"),
    )

    if prev_item is not None and prev_item.properties.get("fair:pinned"):
        item.properties["fair:pinned"] = True

    from upath import UPath

    if UPath(checkpoint_href).protocol:
        if errs := validate_item(item):
            msg = f"Local model schema validation failed: {errs}"
            raise RuntimeError(msg)
        if errs := validate_model_asset_urls(item, required_keys=("checkpoint", "model")):
            msg = f"Asset URL validation failed after upload: {errs}"
            raise RuntimeError(msg)
    else:
        log.warning("Local artifact store detected; skipping schema and URL reachability checks")

    if prev_item:
        deprecate_and_link_successor(catalog_manager, LOCAL_MODELS_COLLECTION, prev_item, self_href)
        log.info("STAC: deprecated %s, added successor-version -> %s", prev_item.id, new_item_id)

    published = catalog_manager.publish_item(LOCAL_MODELS_COLLECTION, item)
    log.info("STAC: published %s to local-models", new_item_id)
    return published


def archive_model_version(
    model_name: str,
    version: Annotated[int, Ge(1)],
    catalog_manager: StacBackend,
) -> pystac.Item:
    client = Client()
    mv = client.get_model_version(model_name, version)
    mv.set_stage(ModelStages.ARCHIVED, force=True)
    log.info("ZenML: %s v%d -> archived", model_name, version)

    item_id = str(mv.id)
    item = catalog_manager.deprecate_item(LOCAL_MODELS_COLLECTION, item_id)
    log.info("STAC: deprecated %s", item_id)
    return item


def delete_model_version(
    model_name: str,
    version: Annotated[int, Ge(1)],
    catalog_manager: StacBackend,
) -> None:
    client = Client()
    mv = client.get_model_version(model_name, version)
    client.delete_model_version(mv.id)
    log.info("ZenML: deleted %s v%d", model_name, version)

    item_id = str(mv.id)
    catalog_manager.delete_item(LOCAL_MODELS_COLLECTION, item_id)
    log.info("STAC: removed %s", item_id)


def delete_model(
    model_name: str,
    catalog_manager: StacBackend,
) -> None:
    client = Client()
    # STAC first — need IDs before ZenML deletes the model
    items = catalog_manager.list_items(LOCAL_MODELS_COLLECTION)
    for item in items:
        if item.properties.get("mlm:name") == model_name:
            catalog_manager.delete_item(LOCAL_MODELS_COLLECTION, item.id)
            log.info("STAC: removed %s", item.id)

    client.delete_model(model_name)
    log.info("ZenML: deleted model %s", model_name)
