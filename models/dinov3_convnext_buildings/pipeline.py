"""dinov3-convnext-buildings: a frozen DINOv3 ConvNeXt-T and a decoder trained on its features.

The decoder predicts the building interior and perimeter, and a vector field pointing toward each building's center.
The buildings are found by following the vectors, and outlined with straight, square walls.

The base model is v1.1-a of LundAISociety/hot-models. Fine-tuning trains only the decoder's output head on the user's
chips (`train.py`); see README.md.
"""

import tempfile
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.inference import predict_in_blocks
from fair.stac.inputs import IMAGE_INPUT
from fair.stac.splits import block_intervals, spatial_split, sum_counts
from fair.utils.data import resolve_directory
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history, log_metric_intervals

from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

MODEL_NAME = "dinov3-convnext-buildings"
DEFAULT_HYPERPARAMETERS: dict[str, Any] = {
    "epochs": 50,
    "early_stop_patience": 10,
    "samples_per_epoch": 48,
    "batch_size": 8,
    "learning_rate": 2e-4,
    "weight_decay": 1e-4,
    "l2_to_base": 3e-3,
    "val_ratio": 0.2,
    "test_ratio": 0.1,
    "split_seed": 42,
    "tune_postprocess_trials": 15,
}


def _hp(hyperparameters: dict[str, Any], key: str) -> Any:
    return hyperparameters.get(key, DEFAULT_HYPERPARAMETERS[key])


def _download_checkpoint(url: str) -> Path:
    """The checkpoint at `url` (https, s3 or a local path) as a local file."""
    from upath import UPath

    source = UPath(url)
    if not source.protocol or source.protocol == "file":
        return Path(source.path)
    local = Path(tempfile.mkdtemp()) / (source.name or "checkpoint.pt")
    local.write_bytes(source.read_bytes())
    return local


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    from . import data

    names = [p.name for p in data.chip_paths(Path(resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")))]
    info = spatial_split(
        names,
        float(_hp(hyperparameters, "val_ratio")),
        float(_hp(hyperparameters, "test_ratio")),
        int(_hp(hyperparameters, "split_seed")),
        labels=dataset_labels,
    )
    log_metadata(metadata={"fair/split": info})
    return info


@step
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
    """Fine-tune the decoder's output head on the train split, keeping the epoch with the lowest val loss."""
    import mlflow

    from . import data, net, train

    chips_dir = Path(resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*"))
    labels = data.Labels(data.read_labels(data.labels_file(Path(resolve_directory(dataset_labels, "*.geojson")))))
    model = net.load(_download_checkpoint(base_model_weights))
    val_names = split_info["val_chip_names"]

    def on_epoch(epoch: int, train_loss: float, val_loss: float | None) -> None:
        mlflow.log_metric("train_loss", train_loss, step=epoch)  # ty: ignore[possibly-missing-attribute]
        if val_loss is not None:
            mlflow.log_metric("val_loss", val_loss, step=epoch)  # ty: ignore[possibly-missing-attribute]

    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        result = train.fit(
            model,
            train.samples(chips_dir, split_info["train_chip_names"], labels),
            train.samples(chips_dir, val_names, labels) if val_names else None,
            epochs=int(_hp(hyperparameters, "epochs")),
            samples_per_epoch=int(_hp(hyperparameters, "samples_per_epoch")),
            batch_size=int(_hp(hyperparameters, "batch_size")),
            learning_rate=float(_hp(hyperparameters, "learning_rate")),
            weight_decay=float(_hp(hyperparameters, "weight_decay")),
            l2_to_base=float(_hp(hyperparameters, "l2_to_base")),
            patience=int(_hp(hyperparameters, "early_stop_patience")),
            on_epoch=on_epoch,
        )
    log_metadata(metadata={"fair/finetune": {"chosen_epoch": result.chosen, "epochs_run": len(result.losses)}})
    log_loss_history(*train.loss_history(result))
    return model.cpu().eval()


@step
def evaluate_model(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    num_classes: int = 2,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Pixel IoU and instance precision / recall / F1 / panoptic quality on the test split, with the default inference
    parameters, for the fine-tuned model and, as its baseline, the base model."""
    from . import data, net, post, train

    chips_dir = Path(resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*"))
    labels = data.Labels(data.read_labels(data.labels_file(Path(resolve_directory(dataset_labels, "*.geojson")))))
    test_names = split_info["test_chip_names"]
    settings = post.Settings()

    def counts(run: Any) -> dict[str, dict[str, float]]:
        found = train.chip_maps(run, chips_dir, test_names, labels, settings.sliding_stride)
        pairs = zip(test_names, found, strict=True)
        return {name: train.chip_counts(maps, truth, settings) for name, (maps, truth) in pairs}

    fine = counts(train.torch_runner(trained_model))
    metrics = train.pooled_scores(sum_counts(fine))
    log_evaluation_results(metrics)
    base = counts(train.torch_runner(net.load(_download_checkpoint(base_model_weights))))
    log_baseline_metrics(train.pooled_scores(sum_counts(base)))
    log_metric_intervals(block_intervals(fine, train.interval_scores, split_info["block_size"], baseline_counts=base))
    return metrics


@step
def tune_postprocess(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
) -> Annotated[dict[str, Any], "recommended_inference_params"]:
    """The inference parameters fitted to the train chips with Optuna and kept only if they beat the defaults on val
    (tune.py)."""
    from . import data, train, tune

    chips_dir = Path(resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*"))
    labels = data.Labels(data.read_labels(data.labels_file(Path(resolve_directory(dataset_labels, "*.geojson")))))
    result = tune.tune(
        train.torch_runner(trained_model),
        chips_dir,
        split_info["train_chip_names"],
        split_info["val_chip_names"],
        labels,
        n_trials=int(_hp(hyperparameters, "tune_postprocess_trials")),
        seed=int(split_info["seed"]),
    )
    log_metadata(metadata={"fair/tune_postprocess": result})
    return result["best_params"]


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(
    trained_model: Any,
    hyperparameters: dict[str, Any],
    num_classes: int = 2,
) -> Annotated[bytes, "onnx_model"]:
    """The network with a sigmoid and the enlargement to 512 px as one ONNX graph: `image` float32 (B, 3, 256, 256),
    normalized -> `maps` float32 (B, 4, 512, 512)."""
    from . import net

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.onnx"
        net.export_onnx(trained_model, path)
        return path.read_bytes()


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
        hyperparameters=hyperparameters,
        split_info=split_info,
        base_model_weights=base_model_weights,
        num_classes=num_classes,
    )
    tune_postprocess(
        trained_model=trained,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=split_info,
    )
    export_onnx(trained_model=trained, hyperparameters=hyperparameters, num_classes=num_classes)


@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any] | None = None,
) -> None:
    run_inference(
        model_uri=model_uri,
        input_images=input_images,
        inference_params=inference_params or {},
    )
