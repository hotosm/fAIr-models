from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any

import pystac

from fair.params import inference_params, training_params
from fair.stac.constants import (
    BATCH_INFERENCE_ASSET,
    CONTAINER_REGISTRIES,
    INFERENCE_ASSET,
    OCI_IMAGE_INDEX_TYPE,
    TRAINING_ASSET,
)
from fair.stac.inputs import dataset_chips_assets, input_names, require_imagery_for_inputs
from fair.stac.validators import batch_runtime, validate_inference_params
from fair.utils.data import http_url_to_s3_uri

logger = logging.getLogger(__name__)

LABEL_DOMAIN = os.environ.get("FAIR_LABEL_DOMAIN", "fair.dev")


def _normalize_container_href(href: str) -> str:
    """Fix container registry URLs that PySTAC made relative."""
    for registry in CONTAINER_REGISTRIES:
        if (idx := href.find(registry)) != -1:
            return href[idx:]
    return href


def _extract_num_classes(mlm_output: list[dict[str, Any]]) -> int | None:
    if not mlm_output:
        return None
    classes = mlm_output[0].get("classification:classes", [])
    return len(classes) if classes else None


def _extract_class_names(mlm_output: list[dict[str, Any]]) -> list[str] | None:
    if not mlm_output:
        return None
    classes = mlm_output[0].get("classification:classes", [])
    return [c["name"] for c in classes if "name" in c] or None


def _force_cpu_mode() -> bool:
    return os.environ.get("FAIR_FORCE_CPU", "").lower() in {"1", "true", "yes", "on"}


def _workload_selector(workload: str) -> dict[str, str]:
    return {f"{LABEL_DOMAIN}/{workload}": "true"}


def _workload_toleration(workload: str) -> dict[str, str]:
    return {"key": f"{LABEL_DOMAIN}/{workload}", "operator": "Equal", "value": "true", "effect": "NoSchedule"}


# ZenML's Kubernetes orchestrator sets the step Job backoffLimit from max_retries and ignores delay and backoff.
_INFERENCE_STEP_RETRY = {"max_retries": 2}

_WORKLOAD_RESOURCE_DEFAULTS: dict[str, dict[str, str]] = {
    "training": {"memory_request": "2Gi", "memory_limit": "2.5Gi"},
    "inference": {"memory_request": "1Gi", "memory_limit": "2Gi"},
}


def _resource_value(item: pystac.Item, workload: str, resource: str) -> str | None:
    if workload == "inference":
        # Same STAC keys as the Knative service (fair/infra/knative.py).
        value = item.properties.get(f"fair:{resource}")
        return str(value) if value is not None else _WORKLOAD_RESOURCE_DEFAULTS["inference"].get(resource)
    upper_workload = workload.upper()
    upper_resource = resource.upper()
    return (
        os.environ.get(f"FAIR_{upper_workload}_{upper_resource}")
        or os.environ.get(f"FAIR_K8S_{upper_resource}")
        or _WORKLOAD_RESOURCE_DEFAULTS.get(workload, {}).get(resource)
    )


def _cpu_resources(item: pystac.Item, workload: str) -> dict[str, dict[str, str]]:
    resources: dict[str, dict[str, str]] = {"requests": {}, "limits": {}}
    memory_request = _resource_value(item, workload, "memory_request")
    memory_limit = _resource_value(item, workload, "memory_limit")
    cpu_request = _resource_value(item, workload, "cpu_request")
    cpu_limit = _resource_value(item, workload, "cpu_limit")
    if memory_request:
        resources["requests"]["memory"] = memory_request
    if memory_limit:
        resources["limits"]["memory"] = memory_limit
    if cpu_request:
        resources["requests"]["cpu"] = cpu_request
    if cpu_limit:
        resources["limits"]["cpu"] = cpu_limit
    return resources


_WORKLOAD_ASSETS = {"training": TRAINING_ASSET, "inference": INFERENCE_ASSET}


def _accelerator(item: pystac.Item, workload: str) -> tuple[str | None, str]:
    """Accelerator fields of the workload's runtime asset, else the item's; MLM allows both levels."""
    asset = item.assets.get(_WORKLOAD_ASSETS[workload])
    fields = asset.extra_fields if asset is not None else {}
    accelerator = fields.get("mlm:accelerator", item.properties.get("mlm:accelerator"))
    count = fields.get("mlm:accelerator_count", item.properties.get("mlm:accelerator_count", 1))
    return accelerator, str(count)


# /dev/shm is 64 MiB in a pod and PyTorch dataloader workers fill it; tmpfs without sizeLimit follows KEP-1967.
_SHARED_MEMORY = {
    "volumes": [{"name": "shared-memory", "emptyDir": {"medium": "Memory"}}],
    "volume_mounts": [{"name": "shared-memory", "mountPath": "/dev/shm"}],
}


def _scheduling_settings(item: pystac.Item, workload: str, resources_item: pystac.Item | None = None) -> dict[str, Any]:
    cpu_resources = _cpu_resources(resources_item or item, workload)

    if _force_cpu_mode():
        return {
            "orchestrator.kubernetes": {
                "pod_settings": {
                    **_SHARED_MEMORY,
                    "node_selectors": _workload_selector(workload),
                    "tolerations": [_workload_toleration(workload)],
                    "resources": cpu_resources,
                }
            }
        }

    accelerator, count = _accelerator(item, workload)
    if not accelerator or accelerator in ("amd64", "cpu"):
        return {
            "orchestrator.kubernetes": {
                "pod_settings": {
                    **_SHARED_MEMORY,
                    "node_selectors": _workload_selector(workload),
                    "tolerations": [_workload_toleration(workload)],
                    "resources": cpu_resources,
                }
            }
        }
    return {
        "orchestrator.kubernetes": {
            "pod_settings": {
                **_SHARED_MEMORY,
                "node_selectors": _workload_selector(workload),
                "resources": {"requests": {"nvidia.com/gpu": count}, "limits": {"nvidia.com/gpu": count}},
                "tolerations": [
                    _workload_toleration(workload),
                    {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"},
                ],
            }
        }
    }


def generate_training_config(
    base_model_item: pystac.Item,
    dataset_item: pystac.Item,
    model_name: str,
    overrides: dict[str, Any] | None = None,
    *,
    labels_href: str,
    experiment_tracker: str | None = None,
) -> dict[str, Any]:
    """ZenML training config; `labels_href` points at labels already adapted to the model's class values."""
    # ZenML config schema: https://docs.zenml.io/concepts/steps_and_pipelines/yaml_configuration
    props = base_model_item.properties

    hyperparams: dict[str, Any] = training_params(props.get("mlm:hyperparameters", {}))
    num_classes = _extract_num_classes(props.get("mlm:output", []))
    class_names = _extract_class_names(props.get("mlm:output", []))

    ds_props = dataset_item.assets
    chips_assets = dataset_chips_assets(base_model_item, dataset_item)
    if missing := [name for name in input_names(base_model_item) if name not in chips_assets]:
        msg = f"Dataset item '{dataset_item.id}' has no chips for model input(s): {', '.join(missing)}"
        raise KeyError(msg)

    checkpoint_asset = base_model_item.assets.get("checkpoint")
    if checkpoint_asset is None:
        msg = f"Base model item '{base_model_item.id}' missing 'checkpoint' asset"
        raise KeyError(msg)

    if overrides:
        spec_keys = {s["key"] for s in props.get("fair:hyperparameters_spec", []) if isinstance(s, dict)}
        unknown = sorted(k for k in overrides if k not in spec_keys)
        if unknown:
            logger.warning(
                "Dropping unrecognized hyperparameter override(s) for '%s' (not in fair:hyperparameters_spec): %s",
                base_model_item.id,
                ", ".join(unknown),
            )
        hyperparams.update({k: v for k, v in overrides.items() if k in spec_keys})

    parameters: dict[str, Any] = {
        "base_model_weights": http_url_to_s3_uri(checkpoint_asset.href),
        "dataset_chips": {name: http_url_to_s3_uri(ds_props[key].href) for name, key in chips_assets.items()},
        "dataset_labels": http_url_to_s3_uri(labels_href),
        "hyperparameters": hyperparams,
    }
    if num_classes is not None:
        parameters["num_classes"] = num_classes

    train_step_params: dict[str, Any] = {
        "model_name": model_name,
        "base_model_id": base_model_item.id,
        "dataset_id": dataset_item.id,
    }
    eval_step_params: dict[str, Any] = {}
    if class_names is not None:
        eval_step_params["class_names"] = class_names

    epochs = hyperparams.get("epochs")
    batch_size = hyperparams.get("batch_size")
    run_suffix = "_".join(
        part
        for part in (
            f"e{epochs}" if epochs is not None else None,
            f"b{batch_size}" if batch_size is not None else None,
        )
        if part
    )
    run_name_parts = [model_name, dataset_item.id]
    if run_suffix:
        run_name_parts.append(run_suffix)
    run_name_parts.extend(("{date}", "{time}"))
    run_name = "__".join(run_name_parts)

    config: dict[str, Any] = {
        "run_name": run_name,
        "model": {"name": model_name},
        "parameters": parameters,
        "tags": list(
            dict.fromkeys(
                [
                    f"model:{model_name}",
                    f"base-model:{base_model_item.id}",
                    f"dataset:{dataset_item.id}",
                ]
            )
        ),
    }

    runtime = base_model_item.assets[TRAINING_ASSET]
    if runtime.media_type == OCI_IMAGE_INDEX_TYPE:
        docker_cfg: dict[str, Any] = {
            "parent_image": _normalize_container_href(runtime.href),
            "skip_build": True,
        }
        config["settings"] = {"docker": docker_cfg}

    if experiment_tracker:
        config.setdefault("steps", {}).setdefault("train_model", {})["experiment_tracker"] = experiment_tracker
        config.setdefault("steps", {}).setdefault("evaluate_model", {})["experiment_tracker"] = experiment_tracker
        config.setdefault("settings", {})["experiment_tracker.mlflow"] = {
            "experiment_name": model_name,
        }

    if train_step_params:
        config.setdefault("steps", {}).setdefault("train_model", {}).setdefault("parameters", {}).update(
            train_step_params
        )
    if eval_step_params:
        config.setdefault("steps", {}).setdefault("evaluate_model", {}).setdefault("parameters", {}).update(
            eval_step_params
        )

    k8s = _scheduling_settings(base_model_item, "training")
    if k8s:
        config.setdefault("steps", {}).setdefault("train_model", {}).setdefault("settings", {}).update(k8s)
        config.setdefault("steps", {}).setdefault("evaluate_model", {}).setdefault("settings", {}).update(k8s)

    return config


def generate_inference_config(
    model_item: pystac.Item,
    input_images: Mapping[str, str],
    overrides: dict[str, Any] | None = None,
    *,
    resources_item: pystac.Item | None = None,
) -> dict[str, Any]:
    """`input_images` maps input names to chips paths; `resources_item` declares the pod resources."""
    # Works for both base-model and local-model items (same MLM structure)
    props = model_item.properties

    model_asset = model_item.assets.get("model")
    if model_asset is None:
        msg = f"Model item '{model_item.id}' missing 'model' (ONNX) asset"
        raise KeyError(msg)

    params = inference_params(props.get("mlm:hyperparameters", {}))
    if overrides:
        validate_inference_params(overrides, model_item)
        params.update(overrides)

    names = require_imagery_for_inputs(model_item, input_images)
    chips = {name: http_url_to_s3_uri(input_images[name]) for name in names}
    parameters: dict[str, Any] = {
        "model_uri": http_url_to_s3_uri(model_asset.href),
        "input_images": chips,
        "inference_params": params,
    }

    config: dict[str, Any] = {
        "parameters": parameters,
        "tags": [
            f"model:{model_item.id}",
        ],
    }

    runtime = batch_runtime(model_item.assets)
    if runtime is None:
        msg = (
            f"Model item '{model_item.id}' has neither '{TRAINING_ASSET}' nor '{BATCH_INFERENCE_ASSET}'; "
            "batch inference needs a full toolchain image"
        )
        raise KeyError(msg)
    if runtime.media_type == OCI_IMAGE_INDEX_TYPE:
        docker_cfg: dict[str, Any] = {
            "parent_image": _normalize_container_href(runtime.href),
            "skip_build": True,
        }
        config["settings"] = {"docker": docker_cfg}

    config["retry"] = dict(_INFERENCE_STEP_RETRY)
    k8s = _scheduling_settings(model_item, "inference", resources_item)
    if k8s:
        config.setdefault("steps", {}).setdefault("run_inference", {}).setdefault("settings", {}).update(k8s)

    return config
