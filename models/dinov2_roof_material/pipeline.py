"""dinov2-roof-material: a fine-tuned DINOv2 ViT-S/14 that gives each building footprint a roof material, delegating
training and inference to the `fair-rooftop` library."""

import json
import tempfile
from functools import partial
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.inference import predict_in_blocks
from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history

from .predict import buildings_geojson_uri, fetch_buildings
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

SEED = 42  # of the split and of training


def _chips_dir(images: dict[str, str]) -> Path:
    return resolve_directory(images[IMAGE_INPUT], "*.tif*")


def _read_labels(dataset_labels: str) -> list[dict[str, Any]]:
    labels_files = sorted(resolve_directory(dataset_labels, "*.geojson").glob("*.geojson"))
    if len(labels_files) != 1:
        raise ValueError(f"expected one labels GeoJSON in {dataset_labels}, found {len(labels_files)}")
    return json.loads(labels_files[0].read_bytes())["features"]


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    """Seeded split of the zoom 18 tiles that have labelled roofs, with about val_ratio of each class in val."""
    from fair_rooftop.area import split_chips

    val_ratio = float(hyperparameters["val_ratio"])
    split = split_chips(_chips_dir(dataset_chips), _read_labels(dataset_labels), val_ratio, SEED)
    info = {
        "strategy": "spatial",
        "val_ratio": val_ratio,
        "seed": SEED,
        "train_count": len(split["train"]),
        "val_count": len(split["val"]),
        "train_chip_names": split["train"],
        "val_chip_names": split["val"],
        "description": "Whole zoom 18 tiles with labelled roofs go to val, about val_ratio of the roofs of each class.",
    }
    log_metadata(metadata={"fair/split": info})
    return info


@step(output_materializers={"trained_model_artifact": CheckpointBytesMaterializer})
def train_model(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    base_model_weights: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    num_classes: int,
    model_name: str | None = None,
    base_model_id: str | None = None,
    dataset_id: str | None = None,
) -> Annotated[bytes, "trained_model_artifact"]:
    """Fine-tune on the train chips; ships the base weights unless an epoch has a higher val macro F1."""
    from fair_rooftop.area import build_area_cache
    from fair_rooftop.params import CLASSES
    from fair_rooftop.train import finetune

    if num_classes != len(CLASSES):
        raise ValueError(f"the model has {len(CLASSES)} roof materials, got num_classes={num_classes}")
    chips_dir, labels = _chips_dir(dataset_chips), _read_labels(dataset_labels)
    train_chips, val_chips = split_info["train_chip_names"], split_info["val_chip_names"]
    with tempfile.TemporaryDirectory() as directory:
        work_dir = Path(directory)
        train_cache = build_area_cache(chips_dir, labels, train_chips, avoid=val_chips, out=work_dir / "train")
        val_cache = build_area_cache(chips_dir, labels, val_chips, avoid=[], out=work_dir / "val")
        out_dir = work_dir / "finetune"
        with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
            result = finetune(
                train_cache,
                val_cache,
                resolve_path(base_model_weights),
                out_dir,
                epochs=int(hyperparameters["epochs"]),
                batch_size=int(hyperparameters["batch_size"]),
                learning_rate=float(hyperparameters["learning_rate"]),
                seed=int(split_info["seed"]),
            )
        log_loss_history(result.train_losses, result.val_losses)
        if result.best_epoch == -1:  # best.pt then holds the base weights
            log_metadata(metadata={"fair/finetune_reverted_to_baseline": True})
        return (out_dir / "best.pt").read_bytes()


@step
def evaluate_model(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    split_info: dict[str, Any],
    base_model_weights: str,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Accuracy, macro F1 and the F1 of each class present, over the labelled roofs of the val chips."""
    from fair_rooftop.area import build_area_cache
    from fair_rooftop.train import score_checkpoint

    with tempfile.TemporaryDirectory() as directory:
        work_dir = Path(directory)
        val_cache = build_area_cache(
            _chips_dir(dataset_chips),
            _read_labels(dataset_labels),
            split_info["val_chip_names"],
            avoid=[],
            out=work_dir / "val",
        )
        checkpoint = work_dir / "model.pt"
        checkpoint.write_bytes(trained_model)
        metrics = score_checkpoint(checkpoint, val_cache)
        log_evaluation_results(metrics)
        log_baseline_metrics(score_checkpoint(resolve_path(base_model_weights), val_cache))
    return metrics


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    buildings_uri = buildings_geojson_uri(inference_params)
    session = load_session(model_uri)
    # Fetched once: each block would otherwise fetch its footprints again.
    with tempfile.TemporaryDirectory() as work_dir:
        buildings_path = fetch_buildings(_chips_dir(input_images), buildings_uri, Path(work_dir))
        return predict_in_blocks(
            partial(predict, buildings_path=buildings_path), session, input_images, inference_params
        )


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: bytes) -> Annotated[bytes, "onnx_model"]:
    """Single-file ONNX: `image` float32 (N, 3, 224, 224) -> `cls_logits` (N, 6) and `token_logits` (N, 6, 16, 16)."""
    import onnx
    from fair_rooftop.model import export_checkpoint

    with tempfile.TemporaryDirectory() as directory:
        checkpoint, path = Path(directory) / "model.pt", Path(directory) / "model.onnx"
        checkpoint.write_bytes(trained_model)
        export_checkpoint(checkpoint, path)
        onnx.checker.check_model(str(path))
        return path.read_bytes()


@pipeline
def training_pipeline(
    base_model_weights: str,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    num_classes: int,
    hyperparameters: dict[str, Any],
) -> None:
    split_info = split_dataset(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
    )
    trained = train_model(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        base_model_weights=base_model_weights,
        hyperparameters=hyperparameters,
        split_info=split_info,
        num_classes=num_classes,
    )
    evaluate_model(
        trained_model=trained,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        split_info=split_info,
        base_model_weights=base_model_weights,
    )
    export_onnx(trained_model=trained)


@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> None:
    run_inference(
        model_uri=model_uri,
        input_images=input_images,
        inference_params=inference_params,
    )
