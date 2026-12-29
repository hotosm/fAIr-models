from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pystac
import yaml
from upath import UPath
from zenml.client import Client
from zenml.config import DockerSettings
from zenml.enums import StackComponentType

from fair.bundle import first_chip_width
from fair.infra import knative, registry
from fair.params import inference_params
from fair.stac.api_backend import StacApiBackend
from fair.stac.builders import (
    BaseModelItemParams,
    DatasetItemParams,
    add_bundle_links,
    build_base_model_item,
    build_dataset_item,
)
from fair.stac.catalog_manager import StacCatalogManager
from fair.stac.collections import initialize_catalog
from fair.stac.constants import BASE_MODELS_COLLECTION, DATASETS_COLLECTION, LOCAL_MODELS_COLLECTION, PROJECTION_SCHEMA
from fair.stac.inputs import (
    IMAGE_INPUT,
    chips_hrefs_by_input,
    input_chips_asset,
    input_imagery_title,
    require_imagery_for_inputs,
)
from fair.stac.label_classes import LabelClassError, adapt_features
from fair.stac.location import derive_location_props
from fair.stac.validators import (
    is_trainable,
    validate_compatibility,
    validate_inference_params,
    validate_item,
    validate_model_asset_urls,
)
from fair.stac.versioning import archive_previous_version, delete_item_with_archives, find_previous_active_item
from fair.utils.data import (
    chips_gsd,
    chips_tile_grid,
    count_chips,
    create_dataset_archive,
    http_url_to_s3_uri,
    is_remote,
    mirror,
    resolve_directory,
    resolve_path,
    s3_uri_to_http_url,
    upload_item_assets,
    upload_local_directory,
)
from fair.utils.logging import quiet_third_party_loggers
from fair.utils.storage import DatasetStoragePaths, LocalModelStoragePaths
from fair.zenml.config import generate_inference_config, generate_training_config
from fair.zenml.promotion import promote_model_version, publish_promoted_model

if TYPE_CHECKING:
    from fair.stac.pgstac_backend import PgStacBackend

logger = logging.getLogger(__name__)

_DEFAULT_CATALOG_PATH = "stac_catalog/catalog.json"

_LABEL_FILE_SUFFIXES = (".json", ".geojson", ".csv")

# Training and inference run in the model's own image, which already carries the
# pipeline code. Skipping source download keeps the caller's package tree (e.g. a
# Django app named `datasets`) off sys.path so it can't shadow third-party imports.
_MODEL_IMAGE_DOCKER_SETTINGS = DockerSettings(
    allow_download_from_code_repository=False,
    allow_download_from_artifact_store=False,
)


def _labels_dir_from_href(labels_href: str) -> str:
    if labels_href.lower().endswith(_LABEL_FILE_SUFFIXES):
        return str(UPath(labels_href).parent)
    return labels_href


def _chip_size_of(properties: dict[str, Any]) -> int | None:
    grid = properties.get("tiles:tile_matrix_set")
    return grid["tileMatrix"][0]["tileWidth"] if grid else None


class FairClientError(Exception):
    pass


class FairClient:
    def __init__(
        self,
        *,
        zenml_store_url: str | None = None,
        stac_api_url: str | None = None,
        stac_api_key: str | None = None,
        dsn: str | None = None,
        catalog_path: str = _DEFAULT_CATALOG_PATH,
        user_id: str = "anonymous",
        config_dir: str = "config",
        upload_artifacts: bool = False,
    ) -> None:
        self._zenml_store_url = zenml_store_url
        self._stac_api_url = stac_api_url
        self._stac_api_key = stac_api_key
        self._dsn = dsn
        self._catalog_path = catalog_path
        self.user_id = user_id
        self._config_dir = Path(config_dir)
        self._upload_artifacts = upload_artifacts
        self._cached_backend: StacCatalogManager | PgStacBackend | StacApiBackend | None = None

    def with_user(self, user_id: str) -> UserScopedFairClient:
        """Return a lightweight per-request view that stamps user_id on every call.

        The underlying client (and its cached STAC backend, ZenML connection, config_dir)
        is shared. Use this in long-running processes (Django requests, Celery workers
        etc.) to avoid reconstructing the heavy state on every call.
        """
        return UserScopedFairClient(self, user_id)

    def _artifact_store_prefix(self) -> str | None:
        artifact_store = Client().active_stack.artifact_store
        if artifact_store is None:
            return None
        path = artifact_store.path
        if "://" in path:
            return path.rstrip("/")
        return None

    def _upload_assets_if_remote(self, item: pystac.Item, collection_id: str) -> None:
        if not self._upload_artifacts:
            return
        prefix = self._artifact_store_prefix()
        if prefix is None:
            raise FairClientError(
                "upload_artifacts=True but the active ZenML stack has no remote "
                "artifact store. Configure an S3/MinIO artifact store before calling "
                "register/promote, or pass upload_artifacts=False."
            )
        upload_item_assets(item, prefix, collection_id)

    def _dataset_providers_from_properties(self, props: dict[str, Any], item_id: str) -> list[dict[str, Any]]:
        raw_providers = props.get("providers")
        if not isinstance(raw_providers, list) or not raw_providers:
            raise FairClientError(f"Dataset item '{item_id}' must define a non-empty 'providers' list")

        providers: list[dict[str, Any]] = []
        for raw_provider in raw_providers:
            if not isinstance(raw_provider, dict):
                raise FairClientError(f"Dataset item '{item_id}' has an invalid provider entry")
            providers.append(raw_provider)

        return providers

    def _get_backend(self) -> StacCatalogManager | PgStacBackend | StacApiBackend:
        if self._cached_backend is not None:
            return self._cached_backend
        if self._stac_api_url:
            if self._dsn:
                # pypgstac is optional unless a DSN backend is used.
                from fair.stac.pgstac_backend import PgStacBackend

                self._cached_backend = PgStacBackend(dsn=self._dsn, stac_api_url=self._stac_api_url)
                return self._cached_backend
            self._cached_backend = StacApiBackend(self._stac_api_url, api_key=self._stac_api_key)
            return self._cached_backend
        self._cached_backend = StacCatalogManager(self._catalog_path)
        return self._cached_backend

    def _pipeline_module_from_item(self, item: pystac.Item) -> str:
        src = item.assets.get("source-code")
        if src is None:
            raise FairClientError(f"Item '{item.id}' has no source-code asset")
        entrypoint: str = src.extra_fields.get("mlm:entrypoint", "")
        module = entrypoint.split(":")[0] if ":" in entrypoint else entrypoint
        if not module:
            raise FairClientError(f"Cannot determine pipeline module from entrypoint '{entrypoint}'")
        return module

    def _mirror_asset_to_artifact_store(
        self,
        item: pystac.Item,
        asset_key: str,
        collection_id: str,
    ) -> None:
        asset = item.assets.get(asset_key)
        if asset is None:
            return
        prefix = self._artifact_store_prefix()
        if not prefix:
            raise FairClientError(
                "Artifact store prefix is not configured but upload_artifacts=True; cannot mirror upstream assets."
            )

        source_url = asset.href
        filename = UPath(source_url).name or f"{asset_key}.bin"
        # Include the version so archived items retain their weights.
        version = item.properties.get("version", "1")
        remote_path = f"{prefix}/{collection_id}/{item.id}/v{version}/{asset_key}/{filename}"

        mirror(source_url, remote_path)
        asset.href = s3_uri_to_http_url(remote_path)

    def setup(self) -> None:
        quiet_third_party_loggers()
        zenml_bin = Path(sys.executable).parent / "zenml"
        subprocess.run([str(zenml_bin), "init"], check=True, capture_output=True)
        Path("artifacts").mkdir(exist_ok=True)
        if not self._stac_api_url:
            initialize_catalog(self._catalog_path)
        print("setup: ok")

    def register_base_model(
        self,
        stac_item: str | BaseModelItemParams,
        *,
        knative_template: str | None = None,
        knative_namespace: str | None = None,
        pin_images: bool = True,
    ) -> str:
        cat = self._get_backend()
        if isinstance(stac_item, str):
            item = pystac.Item.from_file(stac_item)
        else:
            item = build_base_model_item(**dataclasses.asdict(stac_item))
        if item.bbox is None:
            raise FairClientError(f"Item '{item.id}' has no bbox; cannot derive coverage")
        item.properties.update(derive_location_props(item.properties, item.bbox))
        if errs := validate_item(item):
            raise FairClientError(f"Schema validation failed: {errs}")
        if errs := validate_model_asset_urls(item):
            raise FairClientError(f"Asset URL validation failed: {errs}")
        if self._stac_api_url and pin_images:
            try:
                registry.pin_image_digests(item)
            except registry.RegistryError as exc:
                raise FairClientError(f"Image digest resolution failed: {exc}") from exc

        prev = find_previous_active_item(cat, BASE_MODELS_COLLECTION, "mlm:name", item.properties.get("mlm:name"))
        if prev:
            version = str(int(prev.properties["version"]) + 1)
            item.properties["version"] = version
        else:
            item.properties.setdefault("version", "1")

        # Deploy and verify before uploads or publication to avoid partial state.
        if self._stac_api_url and knative._knative_serving_installed():
            knative.ensure_knative_service(item, namespace=knative_namespace, template_path=knative_template)

        endpoint_href = self._ensure_inference_endpoint(item)
        if endpoint_href:
            self._verify_predict_service(endpoint_href)

        if self._upload_artifacts:
            self._mirror_asset_to_artifact_store(item, "checkpoint", BASE_MODELS_COLLECTION)
            self._mirror_asset_to_artifact_store(item, "model", BASE_MODELS_COLLECTION)
            if errs := validate_model_asset_urls(item):
                raise FairClientError(f"Mirrored asset URL validation failed: {errs}")
        self._upload_assets_if_remote(item, BASE_MODELS_COLLECTION)

        if prev:
            successor_href = cat.item_href(BASE_MODELS_COLLECTION, item.id)
            archive_previous_version(cat, BASE_MODELS_COLLECTION, prev, successor_href)

        published = cat.publish_item(BASE_MODELS_COLLECTION, item)
        print(f"register: base-model {published.id} v{published.properties['version']}")
        return published.id

    def delete_base_model(self, item_id: str, *, knative_namespace: str | None = None) -> list[str]:
        """Remove the model's KNative service, then its STAC versions; a cluster API error stops the delete."""
        cat = self._get_backend()
        item = cat.get_item(BASE_MODELS_COLLECTION, item_id)
        if self._stac_api_url and knative.cluster_configured():
            knative.delete_knative_service(item.properties.get("mlm:name") or item.id, namespace=knative_namespace)
        return delete_item_with_archives(cat, BASE_MODELS_COLLECTION, item_id)

    def delete_dataset(self, item_id: str) -> list[str]:
        return delete_item_with_archives(self._get_backend(), DATASETS_COLLECTION, item_id)

    def reconcile_knative(
        self,
        *,
        knative_template: str | None = None,
        knative_namespace: str | None = None,
        prune: bool = False,
    ) -> dict[str, list[str]]:
        """Match KNative services to active STAC base models."""
        items = [
            item
            for item in self._get_backend().list_items(BASE_MODELS_COLLECTION)
            if not item.properties.get("deprecated")
        ]
        return knative.reconcile_knative_services(
            items, namespace=knative_namespace, template_path=knative_template, prune=prune
        )

    def _ensure_inference_endpoint(self, item: pystac.Item) -> str | None:
        """Public `/predict` URL for the item, derived from the domain when the item omits one."""
        existing = item.assets.get("mlm:inference-endpoint")
        if existing is not None:
            return existing.href

        # Unset domain = local-dev path with no public k8s exposure, so there
        # is no live `/predict` URL to advertise or check.
        public_domain = os.environ.get("FAIR_PREDICT_DOMAIN")
        if not public_domain:
            return None

        href = knative.public_predict_url(
            item.properties.get("mlm:name") or item.id, public_domain, knative.knative_tag()
        )
        item.add_asset(
            "mlm:inference-endpoint",
            pystac.Asset(
                href=href,
                media_type="application/json",
                roles=["mlm:inference-endpoint"],
            ),
        )
        return href

    def _verify_predict_service(self, endpoint_href: str) -> None:
        """Refuse to register a model whose KNative service is not already serving."""
        timeout = float(os.environ.get("FAIR_KNATIVE_HEALTH_TIMEOUT") or knative.DEFAULT_HEALTH_TIMEOUT)
        try:
            knative.probe_service_health(
                knative.health_url(endpoint_href), timeout=timeout, verify=self._predict_verify_ssl()
            )
        except knative.KnativeServiceUnavailableError as exc:
            raise FairClientError(
                f"KNative predict service is not serving: {exc}. "
                "Deploy it first with `fair knative register <stac-item.json>`."
            ) from exc

    def _register_dataset_from_item(
        self, stac_item_path: str, *, user_id: str, paths: type[DatasetStoragePaths] | None = None
    ) -> str:
        cat = self._get_backend()
        item = pystac.Item.from_file(stac_item_path)
        item.make_asset_hrefs_absolute()

        chips_hrefs = chips_hrefs_by_input({key: asset.href for key, asset in item.assets.items()})
        labels_asset = item.assets.get("labels")
        if not chips_hrefs:
            raise FairClientError(f"Dataset item '{item.id}' has no 'chips-<input name>' asset")
        if labels_asset is None:
            raise FairClientError(f"Dataset item '{item.id}' has no 'labels' asset")

        labels_href = labels_asset.href

        props = item.properties
        title = props.get("title", item.id)
        description = props.get("description", "")
        label_type = props.get("label:type", "vector")
        label_tasks = props.get("label:tasks", [])
        label_classes = props.get("label:classes", [])
        keywords = props.get("keywords", [])
        providers = self._dataset_providers_from_properties(props, item.id)

        label_properties = props.get("label:properties")
        inputs_by_title = {input_imagery_title(name): name for name in chips_hrefs}
        imagery_hrefs: dict[str, str] = {}
        for link in item.links:
            # A source link without an input title belongs to the image input of a single-image dataset.
            name = inputs_by_title.get(link.title or "", IMAGE_INPUT if list(chips_hrefs) == [IMAGE_INPUT] else None)
            if link.rel == "source" and name and (href := link.get_href()):
                imagery_hrefs[name] = href

        chip_count = count_chips(next(iter(chips_hrefs.values())))
        chip_size = _chip_size_of(props)
        grid = chips_tile_grid(next(iter(chips_hrefs.values()))) if chip_count > 0 else None
        prev = find_previous_active_item(cat, DATASETS_COLLECTION, "title", title)
        version = str(int(prev.properties["version"]) + 1) if prev else "1"
        predecessor_href = cat.item_href(DATASETS_COLLECTION, prev.id) if prev else None

        Path("artifacts").mkdir(exist_ok=True)
        archive_path = Path("artifacts") / f"{title}-v{version}.zip"
        labels_dir_str = _labels_dir_from_href(labels_href)
        create_dataset_archive(chips_dirs=chips_hrefs, labels_dir=labels_dir_str, output_path=str(archive_path))

        dataset_item = build_dataset_item(
            label_type=label_type,
            label_tasks=label_tasks,
            label_classes=label_classes,
            keywords=keywords,
            chips_hrefs=chips_hrefs,
            labels_href=labels_href,
            title=title,
            description=description,
            user_id=user_id,
            item_id=item.id,
            chip_count=chip_count if chip_count > 0 else None,
            gsd=chips_gsd(grid[0], chip_size) if grid and chip_size else None,
            chip_size=chip_size,
            chips_zoom=grid[0].z if grid else None,
            chip_name_template=grid[1] if grid else None,
            geometry=item.geometry,
            bbox=item.bbox,
            version=version,
            license_id=props.get("license"),
            providers=providers,
            label_properties=label_properties,
            label_description=props.get("label:description"),
            label_methods=props.get("label:methods"),
            imagery_hrefs=imagery_hrefs,
            predecessor_version_href=predecessor_href,
            download_href=str(archive_path),
        )

        if errs := validate_item(dataset_item):
            raise FairClientError(f"Schema validation failed: {errs}")

        collection_root = paths.ROOT if paths is not None else DATASETS_COLLECTION
        self._upload_assets_if_remote(dataset_item, collection_root)

        if prev:
            successor_href = cat.item_href(DATASETS_COLLECTION, dataset_item.id)
            archive_previous_version(cat, DATASETS_COLLECTION, prev, successor_href)

        published = cat.publish_item(DATASETS_COLLECTION, dataset_item)
        print(f"register: dataset {published.id} v{published.properties['version']}")
        return published.id

    def _register_dataset_from_params(
        self, params: DatasetItemParams, *, user_id: str, paths: type[DatasetStoragePaths] | None = None
    ) -> str:
        cat = self._get_backend()
        title = params.title
        labels_href = params.labels_href

        chip_count = count_chips(next(iter(params.chips_hrefs.values())))
        grid = chips_tile_grid(next(iter(params.chips_hrefs.values()))) if chip_count > 0 else None
        chip_size = params.chip_size
        if grid and params.bundle_hrefs:
            chip_size = chip_size or first_chip_width(next(iter(params.chips_hrefs.values())))
        prev = find_previous_active_item(cat, DATASETS_COLLECTION, "title", title)
        version = str(int(prev.properties["version"]) + 1) if prev else "1"
        predecessor_href = cat.item_href(DATASETS_COLLECTION, prev.id) if prev else None

        Path("artifacts").mkdir(exist_ok=True)
        archive_path = Path("artifacts") / f"{title}-v{version}.zip"
        labels_dir_str = _labels_dir_from_href(labels_href)
        create_dataset_archive(chips_dirs=params.chips_hrefs, labels_dir=labels_dir_str, output_path=str(archive_path))

        fields = dataclasses.asdict(params)
        fields.update(
            user_id=user_id,
            chip_count=chip_count if chip_count > 0 else None,
            gsd=chips_gsd(grid[0], chip_size) if grid and chip_size else None,
            chips_zoom=grid[0].z if grid else None,
            chip_name_template=grid[1] if grid else None,
            version=version,
            predecessor_version_href=predecessor_href,
            download_href=str(archive_path),
        )
        dataset_item = build_dataset_item(**fields)
        if chip_size:
            chips_asset = dataset_item.assets[input_chips_asset(next(iter(params.chips_hrefs)))]
            chips_asset.extra_fields["proj:shape"] = [chip_size, chip_size]
            dataset_item.stac_extensions.append(PROJECTION_SCHEMA)

        if errs := validate_item(dataset_item):
            raise FairClientError(f"Schema validation failed: {errs}")

        collection_root = paths.ROOT if paths is not None else DATASETS_COLLECTION
        self._upload_assets_if_remote(dataset_item, collection_root)
        add_bundle_links(dataset_item)

        if prev:
            successor_href = cat.item_href(DATASETS_COLLECTION, dataset_item.id)
            archive_previous_version(cat, DATASETS_COLLECTION, prev, successor_href)

        published = cat.publish_item(DATASETS_COLLECTION, dataset_item)
        print(f"register: dataset {published.id} v{published.properties['version']}")
        return published.id

    def register_dataset(
        self,
        dataset: str | DatasetItemParams,
        *,
        user_id: str | None = None,
        paths: type[DatasetStoragePaths] | None = None,
    ) -> str:
        effective_user_id = user_id or self.user_id
        if isinstance(dataset, str):
            return self._register_dataset_from_item(dataset, user_id=effective_user_id, paths=paths)
        return self._register_dataset_from_params(dataset, user_id=effective_user_id, paths=paths)

    def _prepare_training_pipeline(
        self,
        *,
        base_model_id: str,
        dataset_id: str,
        model_name: str,
        overrides: dict[str, Any] | None,
        config_dir: Path | str | None = None,
        class_map: dict[str, str] | None = None,
    ) -> tuple[Any, Path]:
        cat = self._get_backend()
        base = cat.get_item(BASE_MODELS_COLLECTION, base_model_id)
        if not is_trainable(base.assets):
            raise FairClientError(
                f"Base model '{base_model_id}' has no 'mlm:training' asset: "
                "it is inference-only and cannot be finetuned"
            )
        try:
            ds = cat.get_item(DATASETS_COLLECTION, dataset_id)
        except KeyError as exc:
            raise FairClientError(f"Dataset '{dataset_id}' not found. Run register_dataset first.") from exc

        if errs := validate_compatibility(base, ds):
            raise FairClientError(f"Incompatible: {errs}")

        cfg_dir = Path(config_dir) if config_dir else self._config_dir
        labels_href = self._adapt_labels(base, ds, model_name, class_map, cfg_dir)

        pipeline_module = self._pipeline_module_from_item(base)
        trackers = Client().active_stack_model.components.get(StackComponentType.EXPERIMENT_TRACKER, [])
        tracker_name = trackers[0].name if trackers else None

        cfg_data = generate_training_config(
            base, ds, model_name, overrides, experiment_tracker=tracker_name, labels_href=labels_href
        )
        cfg_dir.mkdir(parents=True, exist_ok=True)
        train_cfg = cfg_dir / f"train_{model_name}.yaml"
        train_cfg.write_text(yaml.dump(cfg_data, sort_keys=False))

        return importlib.import_module(pipeline_module), train_cfg

    def _adapt_labels(
        self,
        base: pystac.Item,
        ds: pystac.Item,
        model_name: str,
        class_map: dict[str, str] | None,
        cfg_dir: Path,
    ) -> str:
        labels_asset = ds.assets.get("labels")
        if labels_asset is None:
            raise FairClientError(f"Dataset '{ds.id}' has no 'labels' asset")
        source = http_url_to_s3_uri(labels_asset.href)
        if source.lower().endswith(".geojson"):
            files = [resolve_path(source)]
        else:
            files = sorted(resolve_directory(source, "*.geojson").glob("*.geojson"))
        if len(files) != 1:
            raise FairClientError(f"Dataset '{ds.id}' needs one labels GeoJSON, found {len(files)} at {source}")
        collection = json.loads(files[0].read_text())
        try:
            features = adapt_features(collection.get("features", []), ds.properties, base.properties, class_map)
        except LabelClassError as exc:
            raise FairClientError(f"Dataset '{ds.id}' does not fit base model '{base.id}': {exc}") from exc
        text = json.dumps({**collection, "features": features}, separators=(",", ":"))
        digest = hashlib.sha256(text.encode()).hexdigest()[:16]

        local_dir = cfg_dir / "labels" / model_name / digest
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "labels.geojson").write_text(text)
        if not (is_remote(source) or self._upload_artifacts):
            return str(local_dir)
        prefix = self._artifact_store_prefix()
        if prefix is None:
            raise FairClientError("remote dataset labels need a remote artifact store for the adapted labels")
        remote_dir = f"{prefix}/training-labels/{model_name}/{digest}"
        mirror(local_dir, remote_dir)
        return remote_dir

    def finetune(
        self,
        *,
        base_model_id: str,
        dataset_id: str,
        model_name: str,
        overrides: dict[str, Any] | None = None,
        class_map: dict[str, str] | None = None,
    ) -> str:
        """Train `model_name`; `class_map` maps dataset classes (`property=value`) to model class names."""
        mod, train_cfg = self._prepare_training_pipeline(
            base_model_id=base_model_id,
            dataset_id=dataset_id,
            model_name=model_name,
            overrides=overrides,
            class_map=class_map,
        )
        run = mod.training_pipeline.with_options(
            config_path=str(train_cfg),
            enable_cache=False,
            settings={"docker": _MODEL_IMAGE_DOCKER_SETTINGS},
        )()
        if run is None:
            raise RuntimeError("Training pipeline returned no run")
        print(f"finetune: {run.id} ({run.status})")
        return model_name

    def promote(
        self,
        finetuned_model_id: str,
        *,
        base_model_id: str | None = None,
        dataset_id: str | None = None,
        description: str = "",
        title: str | None = None,
        keywords: list[str] | None = None,
        user_id: str | None = None,
        pipeline_run_id: str | None = None,
        paths: type[LocalModelStoragePaths] | None = None,
        providers: list[dict[str, Any]] | None = None,
    ) -> str:
        """Promote a finetuned model version to STAC's local-models collection.s"""
        effective_user_id = user_id or self.user_id
        model_name = finetuned_model_id

        client = Client()
        versions = client.list_model_versions(model=model_name, sort_by="desc:created")
        if not versions:
            raise FairClientError(f"No versions for '{model_name}'. Run finetune first.")

        if pipeline_run_id is None:
            target_version = versions[0]
        else:
            target_version = None
            for candidate in versions:
                links = client.list_model_version_pipeline_run_links(model_version_id=candidate.id)
                for link in links.items:
                    if str(link.pipeline_run.id) == pipeline_run_id:
                        target_version = candidate
                        break
                if target_version is not None:
                    break
            if target_version is None:
                raise FairClientError(f"No version of '{model_name}' was produced by pipeline run {pipeline_run_id}")
        version_number = target_version.number

        resolved_base_id = base_model_id
        resolved_dataset_id = dataset_id
        if resolved_base_id is None or resolved_dataset_id is None:
            run_links = client.list_model_version_pipeline_run_links(model_version_id=target_version.id)
            if run_links.items:
                run = run_links.items[0].pipeline_run
                step = run.steps.get("train_model")
                params: dict[str, Any] = (step.config.parameters if step else run.config.parameters) or {}
                if resolved_base_id is None:
                    resolved_base_id = params.get("base_model_id")
                if resolved_dataset_id is None:
                    resolved_dataset_id = params.get("dataset_id")

        if not resolved_base_id:
            raise FairClientError("Cannot resolve base_model_id. Pass it explicitly to promote().")
        if not resolved_dataset_id:
            raise FairClientError("Cannot resolve dataset_id. Pass it explicitly to promote().")

        cat = self._get_backend()
        item = publish_promoted_model(
            model_name=model_name,
            version=version_number,
            catalog_manager=cat,
            base_model_item_id=resolved_base_id,
            dataset_item_id=resolved_dataset_id,
            user_id=effective_user_id,
            description=description,
            title=title,
            keywords=keywords,
            artifact_store_prefix=self._artifact_store_prefix() if self._upload_artifacts else None,
            paths=paths,
            providers=providers,
        )
        promote_model_version(model_name, version_number)
        print(f"promote: {item.id}")
        return item.id

    def predict_live(
        self,
        model_id: str,
        *,
        imagery: dict[str, str],
        bbox: list[float],
        zoom: int,
        predict_base_url: str | None = None,
        collection: str = LOCAL_MODELS_COLLECTION,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        """`imagery` maps each of the model's input names to a TMS template."""
        cat = self._get_backend()
        try:
            model_item = cat.get_item(collection, model_id)
        except KeyError as exc:
            raise FairClientError(f"Model '{model_id}' not found in '{collection}'") from exc

        model_asset = model_item.assets.get("model")
        if model_asset is None:
            raise FairClientError(f"Model '{model_id}' missing 'model' (ONNX) asset")

        url = self._resolve_predict_url(model_item, collection, predict_base_url)

        try:
            require_imagery_for_inputs(model_item, imagery)
        except ValueError as exc:
            raise FairClientError(str(exc)) from exc
        payload = {
            "model_uri": model_asset.href,
            "imagery": imagery,
            "bbox": bbox,
            "zoom": zoom,
            "params": inference_params(model_item.properties.get("mlm:hyperparameters", {})),
        }

        response = httpx.post(
            url,
            json=payload,
            timeout=timeout,
            verify=self._predict_verify_ssl(),
        )
        response.raise_for_status()
        return response.json()

    def _resolve_predict_url(
        self,
        model_item: pystac.Item,
        collection: str,
        predict_base_url: str | None,
    ) -> str:
        # `predict_base_url` override exists for dev (port-forwarded ksvc).
        if predict_base_url:
            return predict_base_url

        base_item = model_item if collection == BASE_MODELS_COLLECTION else self._base_model_of(model_item)

        endpoint_asset = base_item.assets.get("mlm:inference-endpoint")
        if endpoint_asset is None:
            raise FairClientError(
                f"Base model '{base_item.id}' has no 'mlm:inference-endpoint' asset. "
                "Re-register the model with FAIR_PREDICT_DOMAIN set so the public "
                "predict URL is recorded in STAC."
            )
        return endpoint_asset.href

    def _base_model_of(self, local_model_item: pystac.Item) -> pystac.Item:
        base_id = local_model_item.properties.get("fair:base_model_id")
        if not base_id:
            raise FairClientError(f"Local model '{local_model_item.id}' missing 'fair:base_model_id'")
        return self._get_backend().get_item(BASE_MODELS_COLLECTION, base_id)

    def _predict_verify_ssl(self) -> bool:
        value = os.environ.get("FAIR_PREDICT_VERIFY_SSL")
        if value is None:
            value = os.environ.get("ZENML_STORE_VERIFY_SSL")
        if value is None:
            return True
        return str(value).strip().lower() not in {"0", "false", "no"}

    def submit_finetune(
        self,
        *,
        base_model_id: str,
        dataset_id: str,
        model_name: str,
        overrides: dict[str, Any] | None = None,
        config_dir: Path | str | None = None,
        class_map: dict[str, str] | None = None,
    ) -> str:
        """Non-blocking variant of finetune. Returns the ZenML pipeline run id immediately."""
        mod, train_cfg = self._prepare_training_pipeline(
            base_model_id=base_model_id,
            dataset_id=dataset_id,
            model_name=model_name,
            overrides=overrides,
            config_dir=config_dir,
            class_map=class_map,
        )
        run = mod.training_pipeline.with_options(
            config_path=str(train_cfg),
            enable_cache=False,
            settings={
                "docker": _MODEL_IMAGE_DOCKER_SETTINGS,
                "orchestrator": {"synchronous": False},
            },
        )()
        if run is None:
            raise RuntimeError("Training pipeline returned no run reference")
        return str(run.id)

    def _prepare_inference_pipeline(
        self,
        *,
        local_model_id: str,
        input_images: dict[str, str],
        params: dict[str, Any] | None = None,
        config_dir: Path | str | None = None,
    ) -> tuple[Any, Path]:
        cat = self._get_backend()
        model_item = None
        collection = LOCAL_MODELS_COLLECTION
        for collection in (LOCAL_MODELS_COLLECTION, BASE_MODELS_COLLECTION):
            try:
                model_item = cat.get_item(collection, local_model_id)
                break
            except KeyError:
                continue
        if model_item is None:
            raise FairClientError(
                f"Model '{local_model_id}' not found in local-models or base-models. "
                "Promote a local model or register a base model first."
            )

        pipeline_module = self._pipeline_module_from_item(model_item)
        external = not pipeline_module.startswith("models.")
        require_imagery_for_inputs(model_item, input_images)
        if params:
            validate_inference_params(params, model_item)
        # Resources are declared once, on the base model that every local model is trained from.
        resources_item = model_item if collection == BASE_MODELS_COLLECTION else self._base_model_of(model_item)

        prefix = self._artifact_store_prefix()
        if self._upload_artifacts and prefix:
            local_images = {name: path for name, path in input_images.items() if "://" not in path}
            uploaded = {name: f"{prefix}/predict/{local_model_id}/input/{name}" for name in local_images}
            for name, path in local_images.items():
                upload_local_directory(Path(path), uploaded[name])
            input_images = {**input_images, **uploaded}

        cfg_data = generate_inference_config(model_item, input_images, params, resources_item=resources_item)
        if external:
            cfg_data["parameters"]["entrypoint"] = model_item.assets["source-code"].extra_fields["mlm:entrypoint"]
        cfg_dir = Path(config_dir) if config_dir else self._config_dir
        cfg_dir.mkdir(parents=True, exist_ok=True)
        inf_cfg = cfg_dir / f"inference_{local_model_id[:8]}.yaml"
        inf_cfg.write_text(yaml.dump(cfg_data, sort_keys=False))

        return importlib.import_module("fair.zenml.steps" if external else pipeline_module), inf_cfg

    def submit_predict(
        self,
        *,
        local_model_id: str,
        input_images: dict[str, str],
        params: dict[str, Any] | None = None,
        config_dir: Path | str | None = None,
    ) -> str:
        """Non-blocking variant of predict. Returns the ZenML pipeline run id immediately."""
        mod, inf_cfg = self._prepare_inference_pipeline(
            local_model_id=local_model_id,
            input_images=input_images,
            params=params,
            config_dir=config_dir,
        )
        run = mod.inference_pipeline.with_options(
            config_path=str(inf_cfg),
            enable_cache=False,
            settings={
                "docker": _MODEL_IMAGE_DOCKER_SETTINGS,
                "orchestrator": {"synchronous": False},
            },
        )()
        if run is None:
            raise RuntimeError("Inference pipeline returned no run reference")
        return str(run.id)

    def predict(
        self, local_model_id: str, input_images: dict[str, str], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """`input_images` maps each of the model's input names to a chips directory."""
        mod, inf_cfg = self._prepare_inference_pipeline(
            local_model_id=local_model_id, input_images=input_images, params=params
        )
        run = mod.inference_pipeline.with_options(
            config_path=str(inf_cfg),
            enable_cache=False,
            settings={"docker": _MODEL_IMAGE_DOCKER_SETTINGS},
        )()
        if run is None:
            raise RuntimeError("Inference pipeline returned no run")
        print(f"predict: {run.id} ({run.status})")
        last_step = list(run.steps.values())[-1]
        return last_step.outputs["predictions"][0].load()


class UserScopedFairClient:
    """Per-request proxy stamping a fixed user_id on every call.

    Wraps a long-lived FairClient. All STAC reads, ZenML submissions, and
    promotions go through the wrapped client, but mutating calls receive
    the proxy's user_id rather than the wrapped client's default.
    """

    __slots__ = ("_client", "_user_id")

    def __init__(self, client: FairClient, user_id: str) -> None:
        self._client = client
        self._user_id = user_id

    @property
    def user_id(self) -> str:
        return self._user_id

    def setup(self) -> None:
        self._client.setup()

    def register_base_model(
        self,
        stac_item: str | BaseModelItemParams,
        *,
        knative_template: str | None = None,
        knative_namespace: str | None = None,
    ) -> str:
        return self._client.register_base_model(
            stac_item, knative_template=knative_template, knative_namespace=knative_namespace
        )

    def register_dataset(
        self,
        dataset: str | DatasetItemParams,
        *,
        paths: type[DatasetStoragePaths] | None = None,
    ) -> str:
        return self._client.register_dataset(dataset, user_id=self._user_id, paths=paths)

    def reconcile_knative(
        self,
        *,
        knative_template: str | None = None,
        knative_namespace: str | None = None,
        prune: bool = False,
    ) -> dict[str, list[str]]:
        return self._client.reconcile_knative(
            knative_template=knative_template, knative_namespace=knative_namespace, prune=prune
        )

    def submit_finetune(
        self,
        *,
        base_model_id: str,
        dataset_id: str,
        model_name: str,
        overrides: dict[str, Any] | None = None,
        config_dir: Path | str | None = None,
        class_map: dict[str, str] | None = None,
    ) -> str:
        return self._client.submit_finetune(
            base_model_id=base_model_id,
            dataset_id=dataset_id,
            model_name=model_name,
            overrides=overrides,
            config_dir=config_dir,
            class_map=class_map,
        )

    def submit_predict(
        self,
        *,
        local_model_id: str,
        input_images: dict[str, str],
        params: dict[str, Any] | None = None,
        config_dir: Path | str | None = None,
    ) -> str:
        return self._client.submit_predict(
            local_model_id=local_model_id,
            input_images=input_images,
            params=params,
            config_dir=config_dir,
        )

    def promote(
        self,
        finetuned_model_id: str,
        *,
        base_model_id: str | None = None,
        dataset_id: str | None = None,
        description: str = "",
        title: str | None = None,
        keywords: list[str] | None = None,
        pipeline_run_id: str | None = None,
        paths: type[LocalModelStoragePaths] | None = None,
        providers: list[dict[str, Any]] | None = None,
    ) -> str:
        return self._client.promote(
            finetuned_model_id,
            base_model_id=base_model_id,
            dataset_id=dataset_id,
            description=description,
            title=title,
            keywords=keywords,
            user_id=self._user_id,
            pipeline_run_id=pipeline_run_id,
            paths=paths,
            providers=providers,
        )

    def predict(
        self, local_model_id: str, input_images: dict[str, str], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self._client.predict(local_model_id, input_images, params)

    def predict_live(
        self,
        model_id: str,
        *,
        imagery: dict[str, str],
        bbox: list[float],
        zoom: int,
        predict_base_url: str | None = None,
        collection: str = LOCAL_MODELS_COLLECTION,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        return self._client.predict_live(
            model_id,
            imagery=imagery,
            bbox=bbox,
            zoom=zoom,
            predict_base_url=predict_base_url,
            collection=collection,
            timeout=timeout,
        )

    def get_item(self, collection_id: str, item_id: str) -> pystac.Item:
        return self._client._get_backend().get_item(collection_id, item_id)

    def list_items(self, collection_id: str, *, limit: int | None = None) -> list[pystac.Item]:
        return self._client._get_backend().list_items(collection_id, limit=limit)

    def deprecate_item(self, collection_id: str, item_id: str) -> pystac.Item:
        return self._client._get_backend().deprecate_item(collection_id, item_id)
