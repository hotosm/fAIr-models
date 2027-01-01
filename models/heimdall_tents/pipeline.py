"""Trainable combined tent model: local head adaptation, evaluation and ONNX."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.inference import predict_in_blocks
from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history

from . import ci_zeeburg as ci
from .fair_data import plan_split
from .object_eval import score_objects
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess


def chip_paths(dataset_chips):
    root = Path(resolve_directory(dataset_chips[IMAGE_INPUT], "OAM-*.tif*"))
    paths = [root] if root.is_file() else sorted({*root.rglob("OAM-*.tif"), *root.rglob("OAM-*.tiff")})
    if not paths:
        raise ValueError("No RGB chips found")
    return paths


def split_plan(dataset_chips, dataset_labels, hp):
    from .reviewed import matches, plan, registry

    if "review_profile_sha256" in hp:
        raise ValueError("No caller-supplied sparse profile")
    if ci.enabled(hp):
        registry()
    if IMAGE_INPUT in dataset_chips:
        paths = chip_paths({IMAGE_INPUT: dataset_chips[IMAGE_INPUT]})
        if matches(paths):
            if set(dataset_chips) != {IMAGE_INPUT}:
                raise ValueError("Expected a single linked RGB input")
            return plan(paths, Path(resolve_directory(dataset_labels)), hp)
    labels = Path(resolve_directory(dataset_labels))
    sidecar = (labels if labels.is_dir() else labels.parent) / "split_assignments.json"
    assignments = None
    if sidecar.exists():
        expected = hp.get("split_assignments_sha256")
        if not expected or hashlib.sha256(sidecar.read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen assignments need their exact fingerprint")
        assignments = json.loads(sidecar.read_text())
    elif hp.get("split_assignments_sha256"):
        raise ValueError("Pinned assignments are missing")
    if "licensed_complete_grid" in hp:
        if type(hp["licensed_complete_grid"]) is not bool or "ci_proposal_only" in hp:
            raise ValueError("Invalid or conflicting coverage modes")
        if hp["licensed_complete_grid"]:
            from .registered_data import registered_split

            if assignments is not None or set(dataset_chips) != {IMAGE_INPUT}:
                raise ValueError("Registered grids require one image input and no assignment sidecar")
            return registered_split(chip_paths(dataset_chips), labels, hp)
    from .coverage_adapter import preflight

    partial = preflight(chip_paths(dataset_chips), labels, hp)
    if partial and ci.enabled(hp) and set(dataset_chips) != {IMAGE_INPUT}:
        raise ValueError("Expected only RGB input for Zeeburg")
    if partial:
        if assignments is not None:
            raise ValueError("No sidecar allowed")
        from .smoke_split import smoke

        return smoke(chip_paths(dataset_chips), labels, {k: hp[k] for k in ("val_ratio", "split_seed")})
    return plan_split(
        [p.name for p in chip_paths(dataset_chips)],
        val_ratio=hp.get("val_ratio", 0.2),
        seed=hp.get("split_seed", 42),
        assignments=assignments,
    )


def verify_split(dataset_chips, dataset_labels, hp, split_info):
    if split_plan(dataset_chips, dataset_labels, hp) != split_info:
        raise ValueError("Training/evaluation split changed")


@step
def split_dataset(
    dataset_chips: dict[str, str], dataset_labels: str, hyperparameters: dict[str, Any]
) -> Annotated[dict[str, Any], "split_info"]:
    info = split_plan(dataset_chips, dataset_labels, hyperparameters)
    log_metadata(metadata={"fair/split": info})
    return info


@step(output_materializers={"trained_model_artifact": CheckpointBytesMaterializer})
def train_model(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    base_model_weights: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    num_classes: int = 2,
    model_name: str | None = None,
    base_model_id: str | None = None,
    dataset_id: str | None = None,
) -> Annotated[bytes, "trained_model_artifact"]:
    if num_classes != 2:
        raise ValueError("Exactly background and tent classes are required")
    verify_split(dataset_chips, dataset_labels, hyperparameters, split_info)
    if "profile_sha256" in split_info:
        from . import linked
        from .reviewed import stable

        linked.validate_scope(split_info, hyperparameters)
        import torch

        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(42)
    if hyperparameters.get("licensed_complete_grid") is True and not (dataset_id and dataset_id.strip()):
        raise ValueError("A registered fAIr dataset ID is required for user training")
    from .fusion_model import file_sha, pack_checkpoint, unpack_checkpoint
    from .train_combined import fit

    base = Path(resolve_path(base_model_weights))
    expected = hyperparameters.get("base_checkpoint_sha256")
    if expected and file_sha(base) != expected:
        raise ValueError("Base checkpoint fingerprint mismatch")
    encoded = base.read_bytes()
    model, _payload = unpack_checkpoint(encoded)
    if "profile_sha256" in split_info:
        from .endpoint import verify_endpoint
        from .native import run
        from .reviewed import BASE, require

        require(hashlib.sha256(encoded).hexdigest() == BASE, "frozen checkpoint")
        del _payload, encoded
        evidence = {}
        sealed_onnx = None

        def seal(candidate, rgb, state):
            nonlocal sealed_onnx
            proof, sealed_onnx = verify_endpoint(candidate, rgb, state)
            evidence.update(proof)
            return evidence

        effective = {**split_info["linked_recipe"], "coverage_sha256": split_info["coverage_registry"]}
        with mlflow_training_context(effective, model_name, base_model_id, dataset_id):
            record = run(model, chip_paths(dataset_chips), split_info, hyperparameters, seal)
            from mlflow import log_metric

            for step_no, value in enumerate(record["curve"]):
                log_metric("train_objective", value, step=step_no)
        record["export"] = evidence
        record["effective_recipe"] = effective
        record["record_digest"] = stable(record)
        linked.validate_record(record)
        log_loss_history([record["train_loss"]], [record["validation_loss"]])
        log_metadata(metadata={"heimdall/linked_training": record})
        require(sealed_onnx is not None and hashlib.sha256(sealed_onnx).hexdigest() == evidence["onnx"], "seal drift")
        return pack_checkpoint(model, training_record=record, sealed_onnx=sealed_onnx)
    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        model, record = fit(
            model, chip_paths(dataset_chips), Path(resolve_directory(dataset_labels)), split_info, hyperparameters
        )
        from mlflow import log_metric

        for epoch, (train, val) in enumerate(zip(record["losses"], record["val_losses"], strict=True)):
            log_metric("train_loss", train, step=epoch)
            log_metric("val_loss", val, step=epoch)
    log_loss_history(record["losses"], record["val_losses"])
    record["base_checkpoint_sha256"] = hashlib.sha256(encoded).hexdigest()
    log_metadata(
        metadata={
            "heimdall/training_record": record,
            "fair/recommended_inference_params": {"confidence_threshold": 0.5},
        }
    )
    if record["selected_epoch"] == 0:
        return encoded
    return pack_checkpoint(model, training_record=record)


@step
def evaluate_model(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    num_classes: int = 2,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    if num_classes != 2:
        raise ValueError("Exactly background and tent classes are required")
    verify_split(dataset_chips, dataset_labels, hyperparameters, split_info)
    if "profile_sha256" in split_info:
        from . import linked

        linked.validate_scope(split_info, hyperparameters)
    from .fusion_model import file_sha, unpack_checkpoint
    from .train_combined import score

    model, _record = unpack_checkpoint(trained_model)
    pinned = hyperparameters.get("base_checkpoint_sha256")
    base = Path(resolve_path(base_model_weights))
    if pinned and file_sha(base) != pinned:
        raise ValueError("Base checkpoint changed")
    if "profile_sha256" in split_info:
        from .native import frozen_hash
        from .reviewed import BASE, filehash, require, stable

        record = _record["training_record"]
        require(
            filehash(base) == record["checkpoint"] == BASE and stable(split_info) == record["provenance"],
            "input identity",
        )
        require(frozen_hash(model) == record["frozen_sha256"], "changed base")
        linked.validate_record(record)
        selected = linked.FIXED_EPOCH
        require(hasattr(model, "correction") == bool(selected) and selected == record["selected_epoch"], "selection")
        if selected:
            state = hashlib.sha256(
                b"".join(v.detach().contiguous().numpy().tobytes() for v in model.correction.parameters())
            ).hexdigest()
            require(state == record["endpoint_sha256"], "endpoint drift")
        result = record["endpoint"]["metrics"]
        require(record["selected"]["metrics"] == result, "metric drift")
        log_baseline_metrics(record["baseline"]["metrics"])
        log_metadata(metadata={"heimdall/one_pass": record})
        log_evaluation_results(result)
        return result
    base_model, _ = unpack_checkpoint(base.read_bytes())
    # fAIr's official contract scores test when supplied, otherwise validation.
    name = "test" if split_info["test_count"] else "val"
    names = ci.supervised(split_info, hyperparameters, name)
    paths = chip_paths(dataset_chips)
    labels = Path(resolve_directory(dataset_labels))
    full = hyperparameters.get("licensed_complete_grid") is True
    metrics, counts = score(model, paths, labels, names, licensed_complete_grid=full)
    base_metrics, base_counts = score(base_model, paths, labels, names, licensed_complete_grid=full)
    object_scores, object_record = score_objects(model, paths, labels, names, hyperparameters)
    base_objects, base_object_record = score_objects(base_model, paths, labels, names, hyperparameters)
    if object_record["status"] != base_object_record["status"]:
        raise ValueError("Baseline and adapted polygon evaluation eligibility differs")
    metrics.update(object_scores)
    base_metrics.update(base_objects)
    log_baseline_metrics(base_metrics)
    log_metadata(metadata={"heimdall/polygon_evaluation": {"adapted": object_record, "baseline": base_object_record}})
    log_metadata(
        metadata={
            "heimdall/evaluation": {
                "split": name,
                "threshold": 0.5,
                "ignore": 255,
                "counts": counts,
                "base_counts": base_counts,
                "scope": ci.SCOPE
                if ci.applies(split_info, hyperparameters)
                else "caller-supplied split; independence is not inferred",
            }
        }
    )
    log_evaluation_results(metrics)
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: bytes) -> Annotated[bytes, "onnx_model"]:
    from .compatible_export import export_compatible_onnx as encode_onnx
    from .fusion_model import unpack_checkpoint

    model, payload = unpack_checkpoint(trained_model)
    record = payload.get("training_record", {})
    if hasattr(model, "correction"):
        from .endpoint import sealed_export

        return sealed_export(model, payload)
    if "sealed_onnx" in payload or "export" in record:
        raise ValueError("Linked artifact without correction")
    return encode_onnx(model)


@step
def run_inference(
    model_uri: str, input_images: dict[str, str], inference_params: dict[str, Any]
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    return predict_in_blocks(predict, load_session(model_uri), input_images, inference_params)


@pipeline
def training_pipeline(
    base_model_weights: str,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    num_classes: int,
    hyperparameters: dict[str, Any],
) -> None:
    info = split_dataset(dataset_chips, dataset_labels, hyperparameters)
    checkpoint = train_model(dataset_chips, dataset_labels, base_model_weights, hyperparameters, info, num_classes)
    evaluate_model(checkpoint, dataset_chips, dataset_labels, hyperparameters, info, base_model_weights, num_classes)
    export_onnx(checkpoint)


@pipeline
def inference_pipeline(model_uri: str, input_images: dict[str, str], inference_params: dict[str, Any]) -> None:
    run_inference(model_uri, input_images, inference_params)
