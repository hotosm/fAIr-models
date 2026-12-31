"""fAIr ZenML pipelines for a ChesapeakeRSC v2 RGB road model."""

import io
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.inference import predict_in_blocks
from fair.stac.splits import block_intervals, spatial_split, sum_counts
from fair.utils.data import resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history, log_metric_intervals

from .imagery import chip_paths
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess


@step
def split_dataset(
    dataset_chips: dict[str, str], dataset_labels: str, hyperparameters: dict[str, Any]
) -> Annotated[dict[str, Any], "split_info"]:
    info = spatial_split(
        [path.name for path in chip_paths(dataset_chips["image"])],
        hyperparameters.get("val_ratio", 0.2),
        hyperparameters.get("test_ratio", 0.1),
        hyperparameters.get("split_seed", 42),
        labels=dataset_labels,
    )
    log_metadata(metadata={"fair/split": info})
    return info


def _loader(chips: str, labels: str, names: list[str], params: dict[str, Any], shuffle: bool) -> Any:
    from torch.utils.data import DataLoader

    from .training import RoadChips, collate

    dataset = RoadChips(chips, labels, names, params.get("road_width_m", 4.0))
    return DataLoader(dataset, batch_size=params.get("batch_size", 2), shuffle=shuffle, collate_fn=collate)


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
    import os

    import mlflow
    import torch
    from torch.nn.functional import cross_entropy

    from .training import IGNORE, load_model

    if num_classes != 2:
        raise ValueError("Expected two classes: background and road")
    device = "cuda" if torch.cuda.is_available() and os.getenv("FAIR_FORCE_CPU") != "1" else "cpu"
    loader = _loader(dataset_chips["image"], dataset_labels, split_info["train_chip_names"], hyperparameters, True)
    val_loader = _loader(dataset_chips["image"], dataset_labels, split_info["val_chip_names"], hyperparameters, False)
    model = load_model(resolve_path(base_model_weights)).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=hyperparameters.get("learning_rate", 1e-4))
    train_losses: list[float] = []
    val_losses: list[float] = []
    _, best_f1 = _validate(model, val_loader, device)
    best: dict[str, Any] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        for epoch in range(hyperparameters.get("epochs", 5)):
            model.train()
            total_loss = steps = 0
            for images, labels in loader:
                if not (labels != IGNORE).any():
                    continue
                optimizer.zero_grad()
                loss = cross_entropy(model(images.to(device)), labels.to(device), ignore_index=IGNORE)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                steps += 1
            if not steps:
                raise ValueError("No valid training pixels in the spatial training split")
            train_losses.append(total_loss / steps)
            val_loss, val_f1 = _validate(model, val_loader, device)
            val_losses.append(val_loss)
            if val_f1 > best_f1:
                best_f1, best = val_f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mlflow.log_metric("train_loss", train_losses[-1], step=epoch)  # ty: ignore[possibly-missing-attribute]
            mlflow.log_metric("val_loss", val_losses[-1], step=epoch)  # ty: ignore[possibly-missing-attribute]
            mlflow.log_metric("val_f1", val_f1, step=epoch)  # ty: ignore[possibly-missing-attribute]
    log_loss_history(train_losses, val_losses)
    output = io.BytesIO()
    torch.save(best, output)
    return output.getvalue()


def _validate(model: Any, loader: Any, device: str) -> tuple[float, float]:
    import torch
    from torch.nn.functional import cross_entropy

    from .inference import CONFIDENCE_THRESHOLD
    from .training import IGNORE

    model.eval()
    total_loss = steps = 0
    counts = {"tp": 0, "predicted": 0, "actual": 0}
    with torch.inference_mode():
        for images, labels in loader:
            labels = labels.to(device)
            valid = labels != IGNORE
            if valid.any():
                logits = model(images.to(device))
                total_loss += cross_entropy(logits, labels, ignore_index=IGNORE).item()
                steps += 1
                pred = (logits.softmax(dim=1)[:, 1] > CONFIDENCE_THRESHOLD) & valid
                road = labels == 1
                counts["tp"] += int((pred & road).sum())
                counts["predicted"] += int(pred.sum())
                counts["actual"] += int(road.sum())
    if not steps:
        raise ValueError("No valid validation pixels in the spatial validation split")
    return total_loss / steps, road_metrics(counts)["road_f1"]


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
    import torch

    from .inference import CONFIDENCE_THRESHOLD
    from .training import IGNORE, load_model

    loader = _loader(dataset_chips["image"], dataset_labels, split_info["test_chip_names"], hyperparameters, False)

    def counts(model: Any) -> dict[str, dict[str, int]]:
        model.eval()
        names = iter(path.name for path in loader.dataset.paths)
        found = {}
        with torch.inference_mode():
            for images, labels in loader:
                valid = labels != IGNORE
                # Inference traces roads above this probability, so both models are scored there and not at 0.5.
                pred = (model(images).softmax(dim=1)[:, 1] > CONFIDENCE_THRESHOLD) & valid
                road = labels == 1
                for chip_pred, chip_road in zip(pred, road, strict=True):
                    found[next(names)] = {
                        "tp": int((chip_pred & chip_road).sum()),
                        "predicted": int(chip_pred.sum()),
                        "actual": int(chip_road.sum()),
                    }
        return found

    fine, base = counts(load_model(io.BytesIO(trained_model))), counts(load_model(resolve_path(base_model_weights)))
    metrics = road_metrics(sum_counts(fine))
    log_evaluation_results(metrics)
    log_baseline_metrics(road_metrics(sum_counts(base)))
    log_metric_intervals(block_intervals(fine, road_metrics, split_info["block_size"], baseline_counts=base))
    return metrics


def road_metrics(counts: Mapping[str, float]) -> dict[str, float]:
    """Road F1 and IoU from summed road-pixel counts."""
    tp, both = counts["tp"], counts["predicted"] + counts["actual"]
    return {"road_f1": 2 * tp / max(both, 1), "road_iou": tp / max(both - tp, 1)}


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: bytes) -> Annotated[bytes, "onnx_model"]:
    import onnx
    import torch

    from .training import load_model

    model = load_model(io.BytesIO(trained_model)).eval()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.onnx"
        spatial_axes = {0: "batch", 2: "height", 3: "width"}
        torch.onnx.export(
            model,
            (torch.zeros(1, 3, 256, 256),),
            str(path),
            opset_version=18,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": spatial_axes, "logits": spatial_axes},
            dynamo=False,
        )
        onnx.checker.check_model(str(path))
        return path.read_bytes()


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    return predict_in_blocks(predict, load_session(model_uri), input_images, inference_params, block_size=12, stride=10)


@pipeline
def training_pipeline(
    base_model_weights: str,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    num_classes: int,
    hyperparameters: dict[str, Any],
) -> None:
    info = split_dataset(dataset_chips=dataset_chips, dataset_labels=dataset_labels, hyperparameters=hyperparameters)
    trained = train_model(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        base_model_weights=base_model_weights,
        hyperparameters=hyperparameters,
        split_info=info,
        num_classes=num_classes,
    )
    evaluate_model(
        trained_model=trained,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=info,
        base_model_weights=base_model_weights,
    )
    export_onnx(trained_model=trained)


@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any] | None = None,
) -> None:
    run_inference(model_uri=model_uri, input_images=input_images, inference_params=inference_params or {})
