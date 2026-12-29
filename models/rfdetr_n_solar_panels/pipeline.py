"""rfdetr-n-solar-panels: an RF-DETR Nano (384 px) solar panel detector on OAM chips, fine-tuned, scored and
exported by the Apache-2.0 `fair_solar` library; this module only adapts fAIr's step contract to it. Library and
torch imports stay inside the steps. Serving reads `predict.py` alone."""

import random
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.inference import predict_in_blocks
from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history

from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

METRIC_KEYS = ("precision", "recall", "f1", "ap50")


def _device() -> str:
    from fair_solar.training import cpu_forced

    if cpu_forced():
        return "cpu"
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _labels_geojson(labels_href: str) -> Path:
    if labels_href.endswith((".geojson", ".json")):
        return resolve_path(labels_href)
    root = resolve_directory(labels_href, "*.geojson")
    files = sorted(root.rglob("*.geojson")) or sorted(root.rglob("*.json"))
    if len(files) != 1:
        raise ValueError(f"expected exactly one labels GeoJSON under {labels_href}, found {len(files)}")
    return files[0]


def _chip_names(dataset_chips: dict[str, str]) -> tuple[Path, list[str]]:
    from fair_solar.tiles import chip_paths

    chips_dir = resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")
    names = [path.name for path in chip_paths(chips_dir)]
    if not names:
        raise FileNotFoundError(f"no chips found at {dataset_chips[IMAGE_INPUT]}")
    return chips_dir, names


def _train_selection(train_names: list[str], boxes: dict[str, list[Any]], cap: int, seed: int) -> list[str]:
    """Train chips for the COCO set: all of them, or `cap` of them with labelled chips first (CI and smoke runs)."""
    labelled = [name for name in train_names if boxes.get(name)]
    if not labelled:
        raise ValueError("no labelled chips in the train split: check that the labels overlap the chips")
    empty = [name for name in train_names if not boxes.get(name)]
    if cap <= 0 or cap >= len(train_names):
        return sorted(train_names)
    rng = random.Random(seed)
    chosen = rng.sample(labelled, min(cap, len(labelled)))
    if len(chosen) < cap:
        chosen += rng.sample(empty, cap - len(chosen))
    return sorted(chosen)


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    """Spatial block split of the chips on their OAM tile coordinates (`fair_solar.tiles.spatial_split`)."""
    from fair_solar.params import parse_split_params
    from fair_solar.tiles import spatial_split

    cfg = parse_split_params(hyperparameters)
    _, names = _chip_names(dataset_chips)
    train_names, val_names = spatial_split(names, cfg.val_ratio, cfg.split_seed, cfg.block_size)
    info = {
        "strategy": "spatial",
        "val_ratio": cfg.val_ratio,
        "seed": cfg.split_seed,
        "block_size": cfg.block_size,
        "train_count": len(train_names),
        "val_count": len(val_names),
        "description": (
            f"Spatial block split on OAM-x-y-z tile coordinates ({cfg.block_size}x{cfg.block_size} tile blocks): "
            "whole blocks are assigned to train or validation. Chips must be named OAM-<x>-<y>-<z>.tif; "
            "any other name is rejected."
        ),
        "train_chip_names": train_names,
        "val_chip_names": val_names,
    }
    log_metadata(
        metadata={"fair/split": {k: v for k, v in info.items() if k not in ("train_chip_names", "val_chip_names")}}
    )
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
    """Fine-tune RF-DETR-N on the train split with `fair_solar.training.train_rfdetr`; returns the best checkpoint
    (rfdetr format) as bytes."""
    from fair_solar.params import parse_split_params, parse_train_params
    from fair_solar.training import checkpoint_bytes, labels_for_chips, loss_history, train_rfdetr, write_coco_dataset

    if num_classes != 1:
        raise ValueError(f"rfdetr-n-solar-panels is a single-class detector, got num_classes={num_classes}")
    params = parse_train_params(hyperparameters)
    seed = parse_split_params(hyperparameters).split_seed
    chips_dir, names = _chip_names(dataset_chips)
    boxes = labels_for_chips(chips_dir, _labels_geojson(dataset_labels), names)
    train_names = _train_selection(split_info["train_chip_names"], boxes, params.samples_per_epoch, seed)
    val_names = sorted(split_info["val_chip_names"])
    log_metadata(
        metadata={
            "fair/train_data": {
                "train_chips": len(train_names),
                "labelled_train_chips": sum(1 for n in train_names if boxes.get(n)),
                "train_boxes": int(sum(len(boxes.get(n, [])) for n in train_names)),
                "val_chips": len(val_names),
                "labelled_val_chips": sum(1 for n in val_names if boxes.get(n)),
            }
        }
    )
    work = Path(tempfile.mkdtemp(prefix="rfdetr_train_"))
    try:
        dataset_dir = write_coco_dataset(chips_dir, boxes, train_names, val_names, work / "dataset")
        with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
            best = train_rfdetr(resolve_path(base_model_weights), dataset_dir, work / "run", params, seed, _device())
        train_losses, val_losses = loss_history(work / "run" / "metrics.csv")
        log_loss_history(train_losses, val_losses)
        return checkpoint_bytes(best)
    finally:
        shutil.rmtree(work, ignore_errors=True)


@step
def evaluate_model(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Box precision, recall, F1 (IoU 0.5, configured threshold, counts pooled over the val chips) and AP50 on the
    val split through the exported ONNX (`fair_solar.evaluation.score_session`).

    The base checkpoint is scored the same way on the same chips and logged as the baseline.
    """
    import onnxruntime as ort
    from fair_solar.evaluation import score_session
    from fair_solar.params import parse_inference_params
    from fair_solar.training import checkpoint_bytes, export_onnx_bytes, labels_for_chips

    chips_dir, names = _chip_names(dataset_chips)
    boxes = labels_for_chips(chips_dir, _labels_geojson(dataset_labels), names)
    inference = parse_inference_params(hyperparameters)
    val_names = sorted(split_info["val_chip_names"])

    def score(checkpoint: bytes) -> dict[str, Any]:
        work = Path(tempfile.mkdtemp(prefix="rfdetr_eval_"))
        try:
            onnx_bytes = export_onnx_bytes(checkpoint, work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
        scores = score_session(
            session, chips_dir, boxes, val_names, inference.confidence_threshold, inference.max_detections
        )
        return {key: round(float(scores[key]), 4) for key in METRIC_KEYS}

    metrics = score(trained_model)
    log_evaluation_results(metrics)
    log_baseline_metrics(score(checkpoint_bytes(resolve_path(base_model_weights))))
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(
    trained_model: Any,
    hyperparameters: dict[str, Any],
) -> Annotated[bytes, "onnx_model"]:
    """ONNX of the trained checkpoint: `input` (1, 3, 384, 384) float32 -> `dets` (1, 300, 4), `labels` (1, 300, 2)."""
    from fair_solar.training import export_onnx_bytes

    work = Path(tempfile.mkdtemp(prefix="rfdetr_export_"))
    try:
        return export_onnx_bytes(trained_model, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)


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
    evaluate_model(
        trained_model=trained_model,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=split_info,
        base_model_weights=base_model_weights,
    )
    export_onnx(trained_model=trained_model, hyperparameters=hyperparameters)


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
