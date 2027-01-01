import os
import tempfile
from pathlib import Path
from typing import Annotated, Any

import cloudpickle
from zenml import log_metadata, pipeline, step
from zenml.enums import ArtifactType
from zenml.io import fileio
from zenml.materializers.base_materializer import BaseMaterializer

from fair.inference import predict_in_blocks
from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CHECKPOINT_FILENAME, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history

from .dataset import (
    find_classes_per_block,
    group_chips_by_block,
    leave_gap,
    load_labels,
    prepare_dataset,
    split_blocks,
)
from .evaluate import find_threshold, predict_split, score, score_per_class
from .finetune import create_model, finetune, load_best_epoch, read_loss_history
from .predict import CLASS_NAMES
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess


class ModelMaterializer(BaseMaterializer):
    """Stores the RF-DETR model under the file name that fAIr publishes."""

    ASSOCIATED_TYPES = (object,)
    ASSOCIATED_ARTIFACT_TYPE = ArtifactType.MODEL
    SKIP_REGISTRATION = True

    def save(self, data: Any) -> None:
        with fileio.open(os.path.join(self.uri, CHECKPOINT_FILENAME), "wb") as file:
            cloudpickle.dump(data, file)

    def load(self, data_type: type[Any]) -> Any:
        with fileio.open(os.path.join(self.uri, CHECKPOINT_FILENAME), "rb") as file:
            return cloudpickle.load(file)


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    val_ratio = hyperparameters.get("val_ratio", 0.1)
    test_ratio = hyperparameters.get("test_ratio", 0.2)
    gap_tiles = hyperparameters.get("gap_tiles", 1)
    seed = hyperparameters.get("split_seed", 42)

    chips = group_chips_by_block(resolve_directory(dataset_chips[IMAGE_INPUT], "OAM-*.tif"))
    blocks = list(chips)
    labels = load_labels(resolve_directory(dataset_labels, "*.geojson"))
    classes = find_classes_per_block(labels, block_zoom=blocks[0].z)
    remaining_blocks, val_blocks = split_blocks(blocks, classes, val_ratio)
    train_blocks, test_blocks = split_blocks(remaining_blocks, classes, test_ratio / (1 - val_ratio))

    test_chip_names = [name for block in test_blocks for name in chips[block]]
    train_chip_names, val_chip_names = (
        leave_gap([name for block in split for name in chips[block]], test_chip_names, gap_tiles)
        for split in (train_blocks, val_blocks)
    )
    split_info = {
        "strategy": "spatial",
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "gap_tiles": gap_tiles,
        "seed": seed,
        "train_count": len(train_chip_names),
        "val_count": len(val_chip_names),
        "test_count": len(test_chip_names),
        "train_chip_names": train_chip_names,
        "val_chip_names": val_chip_names,
        "test_chip_names": test_chip_names,
        "description": "One connected area of 4 x 4 tile blocks each for test and validation, with an even share of "
        f"each class. Chips within {gap_tiles} tiles of the test area are left out.",
    }
    log_metadata(metadata={"fair/split": split_info})
    return split_info


@step(output_materializers={"trained_model_artifact": ModelMaterializer})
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
) -> Annotated[Any, "trained_model_artifact"]:
    chips_dir = resolve_directory(dataset_chips[IMAGE_INPUT], "OAM-*.tif")
    labels_dir = resolve_directory(dataset_labels, "*.geojson")
    weights = resolve_path(base_model_weights)
    dataset_dir, out_dir = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())

    prepare_dataset(
        chips_dir,
        labels_dir,
        split_info,
        dataset_dir,
        single_chips=hyperparameters.get("single_chips", False),
        max_background_share=hyperparameters.get("max_background_share", 0.2),
    )
    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        model = finetune(weights, dataset_dir, out_dir, hyperparameters, split_info["seed"])
    log_loss_history(*read_loss_history(out_dir))
    log_metadata(metadata={"fair/val_f1": load_best_epoch(model, weights, out_dir, dataset_dir / "valid")})
    return model


@step
def tune_threshold(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
) -> Annotated[dict[str, Any], "recommended_inference_params"]:
    """The confidence threshold with the best F1 on val, which becomes the default of the fine-tuned model. Empty if
    none beats the current default."""
    chips_dir = resolve_directory(dataset_chips[IMAGE_INPUT], "OAM-*.tif")
    labels_dir = resolve_directory(dataset_labels, "*.geojson")
    default = hyperparameters.get("confidence_threshold", 0.25)
    dataset_dir = Path(tempfile.mkdtemp())

    prepare_dataset(chips_dir, labels_dir, split_info, dataset_dir)
    predictions = predict_split(trained_model, dataset_dir / "valid")
    best = find_threshold(predictions)
    threshold = best["threshold"] if best["f1"] > score(predictions, default)["f1"] else default
    per_class = {name: find_threshold(predictions, [class_id]) for class_id, name in enumerate(CLASS_NAMES)}
    log_metadata(metadata={"fair/best_thresholds": per_class, "fair/recommended_threshold": threshold})
    return {} if threshold == default else {"confidence_threshold": threshold}


@step
def evaluate_model(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    recommended_inference_params: dict[str, Any],
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    chips_dir = resolve_directory(dataset_chips[IMAGE_INPUT], "OAM-*.tif")
    labels_dir = resolve_directory(dataset_labels, "*.geojson")
    base_model = create_model(resolve_path(base_model_weights))
    confidence = hyperparameters.get("confidence_threshold", 0.25)
    dataset_dir = Path(tempfile.mkdtemp())

    prepare_dataset(chips_dir, labels_dir, split_info, dataset_dir)
    tuned_confidence = recommended_inference_params.get("confidence_threshold", confidence)
    metrics = score_per_class(predict_split(trained_model, dataset_dir / "test"), tuned_confidence)
    base_metrics = score_per_class(predict_split(base_model, dataset_dir / "test"), confidence)
    log_evaluation_results(metrics)
    log_baseline_metrics(base_metrics)
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: Any) -> Annotated[bytes, "onnx_model"]:
    import onnx

    onnx_path = trained_model.export(output_dir=tempfile.mkdtemp(), dynamic_batch=True)
    onnx.checker.check_model(onnx_path)
    return onnx_path.read_bytes()


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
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
    split_info = split_dataset(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
    )
    trained_model = train_model(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        base_model_weights=base_model_weights,
        hyperparameters=hyperparameters,
        split_info=split_info,
        num_classes=num_classes,
    )
    recommended_inference_params = tune_threshold(
        trained_model=trained_model,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=split_info,
    )
    evaluate_model(
        trained_model=trained_model,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=split_info,
        base_model_weights=base_model_weights,
        recommended_inference_params=recommended_inference_params,
    )
    export_onnx(trained_model=trained_model)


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
