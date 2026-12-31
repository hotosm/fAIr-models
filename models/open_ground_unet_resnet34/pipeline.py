from typing import Annotated, Any
from urllib.parse import urlparse

from zenml import log_metadata, pipeline, step

from fair.inference import predict_in_blocks
from fair.stac.splits import block_intervals, spatial_split
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history, log_metric_intervals

from .core.config import CLASS_NAMES, NUM_CLASSES, TRAINING_DEFAULTS, settings
from .predict import postprocess, predict, predict_fragments, preprocess

__all__ = [
    "inference_pipeline",
    "postprocess",
    "predict",
    "preprocess",
    "training_pipeline",
]


def local_data(dataset_chips, dataset_labels):
    if set(dataset_chips) != {"image"}:
        raise ValueError("Expected the image input")
    labels = (
        resolve_path(dataset_labels)
        if urlparse(dataset_labels).path.lower().endswith((".geojson", ".json"))
        else resolve_directory(dataset_labels, "*.geojson")
    )
    return resolve_directory(dataset_chips["image"], "*.tif*"), labels


@step
def split_dataset(
    dataset_chips: dict[str, str], dataset_labels: str, hyperparameters: dict[str, Any]
) -> Annotated[dict[str, Any], "split_info"]:
    from .core.dataset import load_labels
    from .predict import chip_paths

    chips, labels = local_data(dataset_chips, dataset_labels)
    load_labels(labels)
    hp = settings(hyperparameters, TRAINING_DEFAULTS)
    info = spatial_split(
        [path.name for path in chip_paths(chips)],
        hp["val_ratio"],
        hp["test_ratio"],
        hp["split_seed"],
        labels=str(labels),
    )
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
    import mlflow

    from .core.augmentation import RESOLUTION_AUGMENTATION
    from .core.dataset import ChipDataset, validate_split
    from .core.training import fit

    if num_classes != NUM_CLASSES:
        raise ValueError("The requested class count does not match the checkpoint")
    validate_split(split_info)
    chips, labels = local_data(dataset_chips, dataset_labels)
    train = ChipDataset(
        chips,
        labels,
        split_info["train_chip_names"],
        augment=True,
        augmentation_config=RESOLUTION_AUGMENTATION,
    )
    log_metadata(metadata={"fair/training_augmentation": RESOLUTION_AUGMENTATION})
    val = ChipDataset(chips, labels, split_info["val_chip_names"])

    def log_epoch(epoch, loss, validation):
        mlflow.log_metric("train_loss", loss, step=epoch)  # ty: ignore[possibly-missing-attribute]
        mlflow.log_metric("val_loss", validation["loss"], step=epoch)  # ty: ignore[possibly-missing-attribute]
        mlflow.log_metric("candidate_iou", validation["candidate_iou"], step=epoch)  # ty: ignore[possibly-missing-attribute]

    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        trained, history = fit(resolve_path(base_model_weights), train, val, hyperparameters, log_epoch)
    log_loss_history(history["train_loss"], history["val_loss"])
    return trained


@step
def evaluate_model(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    import onnxruntime as ort

    from .core.dataset import ChipDataset, validate_split
    from .core.evaluation import evaluate, metrics_from_counts
    from .core.model import export_model, load_model

    if class_names is not None and class_names != CLASS_NAMES:
        raise ValueError("Class order does not match the checkpoint")
    chips, labels = local_data(dataset_chips, dataset_labels)
    validate_split(split_info)
    data = ChipDataset(chips, labels, split_info["test_chip_names"])

    def score(weights):
        session = ort.InferenceSession(export_model(load_model(weights)), providers=["CPUExecutionProvider"])
        return evaluate(session, data, return_counts=True)

    metrics, fine_counts = score(trained_model)
    baseline, base_counts = score(resolve_path(base_model_weights))
    log_evaluation_results(metrics)
    log_baseline_metrics(baseline)
    log_metric_intervals(
        block_intervals(
            fine_counts,
            metrics_from_counts,
            split_info["block_size"],
            baseline_counts=base_counts,
        )
    )
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: bytes) -> Annotated[bytes, "onnx_model"]:
    from .core.model import export_model, load_model

    return export_model(load_model(trained_model))


@step
def run_inference(
    model_uri: str, input_images: dict[str, str], inference_params: dict[str, Any]
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    from .core.config import INFERENCE_DEFAULTS
    from .core.postprocess import finalize_features

    options = settings(inference_params, INFERENCE_DEFAULTS)
    fragments = predict_in_blocks(predict_fragments, load_session(model_uri), input_images, inference_params)
    return finalize_features(
        fragments["features"],
        {0: options["min_area_m2"], 3: options["review_min_area_m2"]},
        options["simplify_tolerance_m"],
        min_width_m=options["min_width_m"],
        connection_width_m=options["connection_width_m"],
    )


@pipeline
def training_pipeline(
    base_model_weights: str,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    num_classes: int,
    hyperparameters: dict[str, Any],
) -> None:
    info = split_dataset(dataset_chips, dataset_labels, hyperparameters)
    trained = train_model(
        dataset_chips,
        dataset_labels,
        base_model_weights,
        hyperparameters,
        info,
        num_classes,
    )
    evaluate_model(
        trained,
        dataset_chips,
        dataset_labels,
        hyperparameters,
        info,
        base_model_weights,
    )
    export_onnx(trained)


@pipeline
def inference_pipeline(model_uri: str, input_images: dict[str, str], inference_params: dict[str, Any]) -> None:
    run_inference(model_uri, input_images, inference_params)
