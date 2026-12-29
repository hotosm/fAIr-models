"""ZenML training and inference pipelines for U-Net/ResNet34 water segmentation."""

import io
import random
import re
from pathlib import Path
from typing import Annotated, Any

import mlflow
from zenml import log_metadata, pipeline, step

from fair.inference import predict_in_blocks
from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import (
    log_evaluation_results,
    mlflow_training_context,
)
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history

from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

MODEL_INPUT_SIZE = 256

_TILE_NAME = re.compile(r"(\d+)-(\d+)-(\d+)\.tiff?$")


def _chip_paths(chips_path: str) -> list[Path]:
    root = resolve_directory(chips_path)
    return sorted(
        list(root.rglob("*.tif")) + list(root.rglob("*.tiff")),
        key=lambda p: p.name,
    )


def _tile_block(name: str, block_size: int) -> tuple[int, int] | str:
    match = _TILE_NAME.search(name)
    if match:
        return (int(match[1]) // block_size, int(match[2]) // block_size)
    # Non-standard names are treated as individual spatial samples.
    return name


def _positive_chip_names(chip_paths: list[Path], labels_path: Path) -> set[str]:
    """Return chip filenames whose footprint intersects at least one polygon label."""
    import rasterio
    from shapely.geometry import box

    from . import train

    labels = train.label_polygons(labels_path)
    if labels.empty:
        return set()
    positives: set[str] = set()
    by_crs: dict[str, Any] = {}
    for path in chip_paths:
        with rasterio.open(path) as src:
            crs_key = src.crs.to_string() if src.crs else ""
            if crs_key not in by_crs:
                by_crs[crs_key] = labels.to_crs(src.crs) if src.crs else labels
            footprint = box(*src.bounds)
            if by_crs[crs_key].intersects(footprint).any():
                positives.add(path.name)
    return positives


def _spatial_block_split(
    chip_paths: list[Path],
    val_ratio: float,
    seed: int,
    block_size: int,
    positive_names: set[str] | None = None,
):
    blocks: dict[tuple[int, int] | str, list[str]] = {}
    for path in chip_paths:
        blocks.setdefault(_tile_block(path.name, block_size), []).append(path.name)
    while len(blocks) < 2 and block_size > 1:
        block_size = max(1, block_size // 2)
        blocks = {}
        for path in chip_paths:
            blocks.setdefault(_tile_block(path.name, block_size), []).append(path.name)
    if len(blocks) < 2:
        raise ValueError("Need at least two distinct OAM chips/blocks for train/validation split")
    keys: list[tuple[int, int] | str] = sorted(blocks, key=lambda k: str(k))
    random.Random(seed).shuffle(keys)
    target = max(1, round(len(chip_paths) * val_ratio))
    val_names: list[str] = []
    for key in keys:
        if len(val_names) >= target:
            break
        if len(val_names) + len(blocks[key]) <= target * 1.5:
            val_names.extend(blocks[key])
    if not val_names or len(val_names) == len(chip_paths):
        smallest = min(blocks, key=lambda k: len(blocks[k]))
        val_names = list(blocks[smallest])
    # If val landed exclusively on negative chips, swap to a block that contains labels
    # while leaving at least one positive chip in train when possible.
    if positive_names and not (set(val_names) & positive_names):
        pos_keys = [k for k in keys if set(blocks[k]) & positive_names]
        balanced = [k for k in pos_keys if positive_names - set(blocks[k])]
        chosen = balanced[0] if balanced else (pos_keys[0] if pos_keys else None)
        if chosen is not None and len(blocks[chosen]) < len(chip_paths):
            val_names = list(blocks[chosen])
    val_set = set(val_names)
    train_names = sorted(p.name for p in chip_paths if p.name not in val_set)
    return train_names, sorted(val_names), block_size


def _fair_metrics(metrics: dict[str, float]) -> dict[str, float]:
    """Map train.evaluate() keys to the keys declared in fair:metrics_spec."""
    return {
        "pixel_dice": metrics["dice"],
        "pixel_iou": metrics["iou"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "pixel_accuracy": metrics["accuracy"],
    }


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    chips = _chip_paths(dataset_chips[IMAGE_INPUT])
    if len(chips) < 2:
        raise ValueError(f"Need at least two image chips, found {len(chips)}")
    val_ratio = float(hyperparameters.get("val_ratio", 0.2))
    seed = int(hyperparameters.get("split_seed", 42))
    block_size = int(hyperparameters.get("block_size", 4))
    positive_names = _positive_chip_names(chips, resolve_directory(dataset_labels, "*.geojson"))
    train_names, val_names, block_size = _spatial_block_split(chips, val_ratio, seed, block_size, positive_names)
    split_info = {
        "strategy": "spatial_block",
        "val_ratio": len(val_names) / len(chips),
        "seed": seed,
        "block_size": block_size,
        "train_count": len(train_names),
        "val_count": len(val_names),
        "train_chip_names": train_names,
        "val_chip_names": val_names,
        "description": (
            f"OAM tile chips grouped into {block_size}x{block_size} spatial blocks; "
            "whole blocks assigned to validation to reduce spatial leakage."
        ),
    }
    log_metadata(metadata={"fair/split": split_info})
    return split_info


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
    import torch

    from . import train

    epochs = int(hyperparameters.get("epochs", 10))
    batch_size = int(hyperparameters.get("batch_size", 4))
    learning_rate = float(hyperparameters.get("learning_rate", 1e-4))
    weight_decay = float(hyperparameters.get("weight_decay", 1e-4))
    workers = int(hyperparameters.get("workers", 0))
    seed = int(split_info["seed"])
    train.seed_all(seed)
    target_device = train.device()
    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        model = train.load_model(resolve_path(base_model_weights), target_device)
        chips_dir = resolve_directory(dataset_chips[IMAGE_INPUT])
        labels_path = resolve_directory(dataset_labels, "*.geojson")
        train_loader = train.build_loader(
            chips_dir,
            split_info["train_chip_names"],
            labels_path,
            batch_size=batch_size,
            shuffle=True,
            workers=workers,
        )
        val_loader = train.build_loader(
            chips_dir,
            split_info["val_chip_names"],
            labels_path,
            batch_size=batch_size,
            shuffle=False,
            workers=workers,
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": model.encoder.parameters(), "lr": learning_rate / 10},
                {"params": model.decoder.parameters(), "lr": learning_rate},
                {"params": model.segmentation_head.parameters(), "lr": learning_rate},
            ],
            weight_decay=weight_decay,
        )
        base_metrics = train.evaluate(model, val_loader, target_device)
        best_dice = base_metrics["dice"]
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        train_losses: list[float] = []
        val_losses: list[float] = []
        for epoch in range(epochs):
            model.train()
            for layer in model.encoder.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.eval()
            losses = []
            for x, y, valid in train_loader:
                x, y, valid = x.to(target_device), y.to(target_device), valid.to(target_device)
                optimizer.zero_grad(set_to_none=True)
                loss = train.loss_fn(model(x), y, valid)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            metrics = train.evaluate(model, val_loader, target_device)
            train_loss = sum(losses) / max(len(losses), 1)
            train_losses.append(train_loss)
            val_losses.append(metrics["loss"])
            mlflow.log_metric("train_loss", train_loss, step=epoch)  # ty: ignore[possibly-missing-attribute]
            mlflow.log_metric("val_loss", metrics["loss"], step=epoch)  # ty: ignore[possibly-missing-attribute]
            mlflow.log_metric("val_dice", metrics["dice"], step=epoch)  # ty: ignore[possibly-missing-attribute]
            mlflow.log_metric("val_iou", metrics["iou"], step=epoch)  # ty: ignore[possibly-missing-attribute]
            log_metadata(
                metadata={
                    "epoch": epoch + 1,
                    "loss": train_loss,
                    **{f"val_{k}": v for k, v in metrics.items()},
                }
            )
            print(
                f"epoch {epoch + 1}/{epochs}: train_loss={train_loss:.4f}, "
                f"val_dice={metrics['dice']:.4f}, val_iou={metrics['iou']:.4f}",
                flush=True,
            )
            if metrics["dice"] > best_dice:
                best_dice = metrics["dice"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log_loss_history(train_losses, val_losses)
        model.load_state_dict(best_state)
        return train.checkpoint_bytes(model.cpu())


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
    from . import train

    chips_dir = resolve_directory(dataset_chips[IMAGE_INPUT])
    labels_path = resolve_directory(dataset_labels, "*.geojson")
    target_device = train.device()
    loader = train.build_loader(
        chips_dir,
        split_info["val_chip_names"],
        labels_path,
        batch_size=int(hyperparameters.get("batch_size", 4)),
        shuffle=False,
        workers=0,
    )
    model = train.load_model(io.BytesIO(trained_model), target_device)
    metrics = train.evaluate(model, loader, target_device)
    log_evaluation_results(_fair_metrics(metrics))
    baseline = train.load_model(resolve_path(base_model_weights), target_device)
    log_baseline_metrics(_fair_metrics(train.evaluate(baseline, loader, target_device)))
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(
    trained_model: bytes,
    hyperparameters: dict[str, Any],
    num_classes: int = 2,
) -> Annotated[bytes, "onnx_model"]:
    import torch

    from . import train

    model = train.load_model(io.BytesIO(trained_model), torch.device("cpu"))
    return train.onnx_bytes(model, int(hyperparameters.get("chip_size", MODEL_INPUT_SIZE)))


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
    split_info = split_dataset(dataset_chips, dataset_labels, hyperparameters)
    trained = train_model(
        dataset_chips,
        dataset_labels,
        base_model_weights,
        hyperparameters,
        split_info,
        num_classes,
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
    export_onnx(trained_model=trained, hyperparameters=hyperparameters, num_classes=num_classes)


@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any] | None = None,
) -> None:
    run_inference(model_uri, input_images, inference_params or {})
