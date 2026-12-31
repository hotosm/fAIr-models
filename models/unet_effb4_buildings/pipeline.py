"""ZenML pipeline for UNet EfficientNet-B4 instance segmentation of buildings.

Entrypoints referenced by models/unet_effb4_buildings/stac-item.json.
Pretrained weights: nilsho01/unet-buildings-autorun-v2 (Hugging Face).

Architecture: smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None,
              in_channels=3, classes=4); decode.py documents the output channels and
              the watershed decoding.

Fine-tuning: encoder frozen, decoder trained on all four output channels with the base
training's targets and loss (train.py); spatial block split (blocks about 300 m across on OAM tile coords).

The fAIr client imports this module without torch, so the steps load train.py when they run.
"""

from typing import Annotated, Any

import mlflow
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

MODEL_INPUT_SIZE = 256
NUM_OUTPUT_CHANNELS = 4


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------


def _chip_names(chips_path: str) -> list[str]:
    return sorted(p.name for p in resolve_directory(chips_path, "OAM-*").rglob("OAM-*.tif"))


# ---------------------------------------------------------------------------
# ZenML steps
# ---------------------------------------------------------------------------


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    split_info = spatial_split(
        _chip_names(dataset_chips[IMAGE_INPUT]),
        hyperparameters.get("val_ratio", 0.2),
        hyperparameters.get("test_ratio", 0.1),
        hyperparameters.get("split_seed", 42),
        labels=dataset_labels,
    )
    log_metadata(metadata={"fair/split": split_info})
    return split_info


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
    from . import train

    epochs = hyperparameters["epochs"]
    batch_size = hyperparameters.get("batch_size", 8)
    learning_rate = hyperparameters.get("learning_rate", 5e-5)
    weight_decay = hyperparameters.get("weight_decay", 0.0001)
    chip_size = hyperparameters.get("chip_size", MODEL_INPUT_SIZE)
    samples_per_epoch = hyperparameters.get("samples_per_epoch", 500)
    optimizer_name = hyperparameters.get("optimizer", "AdamW")
    max_grad_norm = hyperparameters.get("max_grad_norm", 1.0)
    scheduler_name = hyperparameters.get("scheduler", "cosine")
    freeze_encoder = hyperparameters.get("freeze_encoder", True)
    seed = split_info["seed"]

    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        device = train.device()
        # num_classes counts the semantic classes (background, building); the head always
        # has NUM_OUTPUT_CHANNELS channels (mask, distance, boundary, centreness).
        model = train.load_base_model(base_model_weights, device)

        if freeze_encoder:
            for param in model.encoder.parameters():
                param.requires_grad = False

        loaders = {
            split: train.build_loader(
                dataset_chips[IMAGE_INPUT],
                split_info[f"{split}_chip_names"],
                dataset_labels,
                chip_size,
                length=samples_per_epoch,
                batch_size=batch_size,
                split=split,
                seed=seed,
            )
            for split in ("train", "val")
        }

        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = train.OPTIMIZERS[optimizer_name](trainable, lr=learning_rate, weight_decay=weight_decay)
        scheduler = train.cosine_schedule(opt, epochs) if scheduler_name == "cosine" else None

        train_losses: list[float] = []
        val_losses: list[float] = []

        by_name = {p.name: p for p in resolve_directory(dataset_chips[IMAGE_INPUT], "OAM-*").rglob("OAM-*.tif")}
        val_chips = [by_name[name] for name in split_info["val_chip_names"]]
        polygons = train.label_polygons(dataset_labels)
        best_f1 = _val_instance_f1(model, device, val_chips, polygons)
        best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for epoch in range(epochs):
            model.train()
            if freeze_encoder:
                # A frozen encoder keeps its BatchNorm statistics too.
                model.encoder.eval()
            total_loss = sum(train.train_step(model, batch, opt, device, max_grad_norm) for batch in loaders["train"])
            if scheduler:
                scheduler.step()
            avg_train_loss = total_loss / max(len(loaders["train"]), 1)
            avg_val_loss = train.val_loss(model, loaders["val"], device)

            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
            val_f1 = _val_instance_f1(model, device, val_chips, polygons)
            if val_f1 > best_f1:
                best_f1, best = val_f1, {k: v.detach().clone() for k, v in model.state_dict().items()}

            mlflow.log_metric("train_loss", avg_train_loss, step=epoch)  # ty: ignore[possibly-missing-attribute]
            mlflow.log_metric("val_loss", avg_val_loss, step=epoch)  # ty: ignore[possibly-missing-attribute]
            mlflow.log_metric("val_f1", val_f1, step=epoch)  # ty: ignore[possibly-missing-attribute]
            log_metadata(metadata={"loss": avg_train_loss, "epoch": epoch + 1})
            msg = f"epoch {epoch + 1}/{epochs}  train_loss={avg_train_loss:.4f}  val_loss={avg_val_loss:.4f}"
            msg += f"  val_f1={val_f1:.4f}"
            print(msg, flush=True)

        log_loss_history(train_losses, val_losses)
        model.load_state_dict(best)

    return model.cpu()


def _val_instance_f1(model: Any, device: str, chips: list[Any], polygons: list[Any]) -> float:
    from . import train

    return train.pooled_scores(sum_counts(train.chip_counts(model, device, chips, polygons)))["instance_f1"]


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
    """Pixel IoU and instance precision / recall / F1 / panoptic quality on the test chips, decoded as `predict`
    decodes them with the default inference parameters, for the fine-tuned model and, as its baseline, the base
    model."""
    from . import train

    device = train.device()
    by_name = {p.name: p for p in resolve_directory(dataset_chips[IMAGE_INPUT], "OAM-*").rglob("OAM-*.tif")}
    test_chips = [by_name[name] for name in split_info["test_chip_names"]]
    polygons = train.label_polygons(dataset_labels)

    fine = train.chip_counts(trained_model, device, test_chips, polygons)
    metrics = train.pooled_scores(sum_counts(fine))
    log_evaluation_results(metrics)
    base = train.chip_counts(train.load_base_model(base_model_weights, device), device, test_chips, polygons)
    log_baseline_metrics(train.pooled_scores(sum_counts(base)))
    log_metric_intervals(block_intervals(fine, train.interval_scores, split_info["block_size"], baseline_counts=base))
    return metrics


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    # fair.serve.base needs the serving extra, which the fAIr client doesn't install
    from fair.serve.base import load_session

    return predict_in_blocks(predict, load_session(model_uri), input_images, inference_params)


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(
    trained_model: Any,
    hyperparameters: dict[str, Any],
    num_classes: int = NUM_OUTPUT_CHANNELS,
) -> Annotated[bytes, "onnx_model"]:
    from . import train

    return train.onnx_bytes(trained_model, hyperparameters.get("chip_size", MODEL_INPUT_SIZE))


# ---------------------------------------------------------------------------
# ZenML pipelines
# ---------------------------------------------------------------------------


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
    evaluate_model(
        trained_model=trained_model,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=split_info,
        base_model_weights=base_model_weights,
        num_classes=num_classes,
    )
    export_onnx(
        trained_model=trained_model,
        hyperparameters=hyperparameters,
        num_classes=num_classes,
    )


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
