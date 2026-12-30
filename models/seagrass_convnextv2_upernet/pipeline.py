"""fAIr ZenML pipelines for the seagrass UPerNet on a ConvNeXt V2-Tiny encoder (zoom-23 drone imagery).

Prediction lives in `predict.py`, which serving imports. The model logic is in the pinned `ss-hot` package, imported
inside the steps: the fAIr client imports this module without it, and the serving image needs neither torch nor timm.
"""

import io
import os
from functools import partial
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.inference import predict_in_blocks
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history

from .predict import chips_dir as _chips_dir
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

# Training settings the pipeline fixes; users change only the ones `fair:hyperparameters_spec` declares.
FIXED_TRAINING = {
    "unfreeze_from": "none",
    "warmup_steps": 50,
    "scheduler": "cosine",
    "max_grad_norm": 1.0,
    "early_stop_patience": 5,
    "split_seed": 42,
    "split_gap": 1,
}
# Confidence thresholds `tune_postprocess` tries on the train chips: fine steps at the low end, where a model fine-tuned
# on a few chips can stay under-confident, then every 0.05.
THRESHOLD_SWEEP = (0.01, 0.02, 0.03, 0.04, *(round(0.05 * i, 2) for i in range(1, 20)))


def _labels_path(href: str) -> Path:
    """The local labels GeoJSON, or a local folder that holds exactly one."""
    if href.lower().endswith((".geojson", ".json")):
        return resolve_path(href)
    return resolve_directory(href, "*.geojson")


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() and os.getenv("FAIR_FORCE_CPU") != "1" else "cpu"


@step
def split_dataset(
    dataset_chips: dict[str, str], dataset_labels: str, hyperparameters: dict[str, Any]
) -> Annotated[dict[str, Any], "split_info"]:
    """Object-aware spatial split of the chips into train and validation, with a gap between them.

    1. Read each chip's OAM tile `x` and `y` from its name, `OAM-x-y-z.tif`, and group the chips into blocks of
       `block_size` x `block_size` tiles: `(x // block_size, y // block_size)`.
    2. Join the blocks that share a labelled object (one OSM feature, even when the labels cut it per tile), so no
       meadow is cut between train and validation.
    3. Shuffle the groups with the fixed `split_seed` (42) and give whole groups to validation until it holds
       `val_ratio` of the chips; a group holding more than half the chips stays in train.
    4. Leave out of both sides the train chips within `split_gap` (1) tiles of a validation chip.
    5. When the groups are too large to give validation any chips, split the plain blocks instead and record it.
    6. Raise if either side is empty: the area needs chips in at least two blocks.
    """
    from ss_hot.dataset import _find_labels_geojson, list_chip_paths, spatial_split

    val_ratio = float(hyperparameters.get("val_ratio", 0.2))
    seed = int(FIXED_TRAINING["split_seed"])
    gap = int(FIXED_TRAINING["split_gap"])
    block_size = int(hyperparameters.get("block_size", 4))
    names = [path.name for path in list_chip_paths(_chips_dir(dataset_chips["image"]))]
    labels = _find_labels_geojson(_labels_path(dataset_labels))  # fAIr may hand over a folder holding the GeoJSON
    strategy = "spatial-object"
    train, val = spatial_split(names, val_ratio, seed, block_size=block_size, labels=labels, gap=gap)
    if not train or not val:
        strategy = "spatial"  # the labelled objects join too many blocks: fall back to the plain blocks
        train, val = spatial_split(names, val_ratio, seed, block_size=block_size, gap=gap)
    if not train or not val:
        raise ValueError(
            f"The spatial split needs chips in at least two blocks of {block_size} x {block_size} tiles; "
            f"got {len(train)} train and {len(val)} validation chips"
        )
    info = {
        "strategy": strategy,
        "description": (
            "Whole blocks of block_size x block_size OAM tiles go to train or validation, blocks that share a labelled "
            "object together; train chips within gap tiles of a validation chip are left out."
            if strategy == "spatial-object"
            else "Whole blocks of block_size x block_size OAM tiles go to train or validation (the labelled "
            "objects joined too many blocks to split by object); train chips within gap tiles of a validation chip "
            "are left out."
        ),
        "val_ratio": len(val) / len(names),
        "seed": seed,
        "block_size": block_size,
        "gap": gap,
        "train_count": len(train),
        "val_count": len(val),
        "gap_count": len(names) - len(train) - len(val),
        "train_chip_names": train,
        "val_chip_names": val,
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
    num_classes: int = 2,
    model_name: str | None = None,
    base_model_id: str | None = None,
    dataset_id: str | None = None,
) -> Annotated[bytes, "trained_model_artifact"]:
    import mlflow
    import torch
    from ss_hot.params import parse_train_params
    from ss_hot.train import train

    if num_classes != 2:
        raise ValueError(f"Expected two classes (background and seagrass), got {num_classes}")
    chips = _chips_dir(dataset_chips["image"])
    cfg = parse_train_params({**hyperparameters, **FIXED_TRAINING, "device": _device()})

    def log_epoch(epoch: int, metrics: dict[str, float]) -> None:
        for key, value in metrics.items():
            mlflow.log_metric(key, value, step=epoch)  # ty: ignore[possibly-missing-attribute]

    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        result = train(
            train_images_dir=chips,
            train_labels=_labels_path(dataset_labels),
            val_images_dir=chips,
            val_labels=_labels_path(dataset_labels),
            cfg=cfg,
            checkpoint=resolve_path(base_model_weights),
            pretrained=False,
            train_names=split_info["train_chip_names"],
            val_names=split_info["val_chip_names"],
            on_epoch_end=log_epoch,
        )
    log_loss_history(result.history["train_loss"], result.history["val_loss"])
    output = io.BytesIO()
    torch.save(result.model.state_dict(), output)
    return output.getvalue()


@step
def tune_postprocess(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
) -> Annotated[dict[str, Any], "recommended_inference_params"]:
    """The `confidence_threshold` fitted to the user's data, which promotion makes the fine-tuned model's default.

    Thresholds are compared on the polygons a user gets (after the postprocess's clean-up), by the mean IoU of seagrass
    and background: seagrass IoU alone rewards marking every pixel as seagrass where most of the area is seagrass.

    1. Score the train chips at every threshold of `THRESHOLD_SWEEP` (0.01 to 0.95) in one pass; keep the best mean IoU.
    2. Score the val chips at that threshold and at the current default (`confidence_threshold`, 0.1 unless set).
    3. Return the fitted threshold when its mean IoU beats the default's on val, otherwise the default.
    """
    from ss_hot.dataset import load_label_source
    from ss_hot.evaluate import best_threshold, score_model
    from ss_hot.export import build_model
    from ss_hot.params import PostprocessParams

    default = float(hyperparameters.get("confidence_threshold", PostprocessParams.threshold))
    chips = _chips_dir(dataset_chips["image"])
    labels = load_label_source(_labels_path(dataset_labels))
    model = build_model(weights=io.BytesIO(trained_model)).to(_device())
    score = partial(score_model, model, images_dir=chips, labels=labels, params=hyperparameters, after_cleanup=True)
    train = score(names=split_info["train_chip_names"], thresholds=THRESHOLD_SWEEP)
    fitted, _ = best_threshold(train, metric="mean_iou")
    val = score(names=split_info["val_chip_names"], thresholds=tuple({default, fitted}))
    chosen = fitted if val[fitted]["mean_iou"] > val[default]["mean_iou"] else default
    log_metadata(
        metadata={
            "fair/tune_postprocess": {
                "default": default,
                "fitted_on_train": fitted,
                "val_mean_iou_default": float(val[default]["mean_iou"]),
                "val_mean_iou_fitted": float(val[fitted]["mean_iou"]),
                "confidence_threshold": chosen,
            }
        }
    )
    return {"confidence_threshold": chosen}


@step
def evaluate_model(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    recommended_inference_params: dict[str, Any] | None = None,
    class_names: list[str] | None = None,  # fAIr's training config passes it to this step
) -> Annotated[dict[str, Any], "metrics"]:
    """Metrics of the polygons a user gets (after the postprocess's clean-up), rasterised and compared with the labels
    on the test split (validation when there is none): the fine-tuned model at the threshold `tune_postprocess` chose,
    the base model at its default."""
    from ss_hot.dataset import load_label_source
    from ss_hot.evaluate import score_model
    from ss_hot.export import build_model
    from ss_hot.params import PostprocessParams

    default = float(hyperparameters.get("confidence_threshold", PostprocessParams.threshold))
    tuned = float((recommended_inference_params or {}).get("confidence_threshold", default))
    chips = _chips_dir(dataset_chips["image"])
    labels = load_label_source(_labels_path(dataset_labels))
    device = _device()
    names = split_info.get("test_chip_names") or split_info["val_chip_names"]  # the test split when there is one

    def score(weights: Any, threshold: float) -> dict[str, float]:
        model = build_model(weights=weights).to(device)
        results = score_model(
            model, images_dir=chips, labels=labels, params=hyperparameters, names=names, thresholds=(threshold,),
            after_cleanup=True,
        )  # fmt: skip
        scores = results[threshold]
        metrics = {f"seagrass_{key}": float(scores[key]) for key in ("iou", "f1", "precision", "recall")}
        return {**metrics, "mean_iou": float(scores["mean_iou"])}

    metrics = score(io.BytesIO(trained_model), tuned)
    log_evaluation_results(metrics)
    log_baseline_metrics(score(resolve_path(base_model_weights), default))
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: bytes) -> Annotated[bytes, "onnx_model"]:
    from ss_hot.export import build_model, export_onnx_bytes

    return export_onnx_bytes(build_model(weights=io.BytesIO(trained_model)))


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
    info = split_dataset(dataset_chips=dataset_chips, dataset_labels=dataset_labels, hyperparameters=hyperparameters)
    trained = train_model(
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        base_model_weights=base_model_weights,
        hyperparameters=hyperparameters,
        split_info=info,
        num_classes=num_classes,
    )
    tuned = tune_postprocess(
        trained_model=trained,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=info,
    )
    evaluate_model(
        trained_model=trained,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=info,
        base_model_weights=base_model_weights,
        recommended_inference_params=tuned,
    )
    export_onnx(trained_model=trained)


@pipeline
def inference_pipeline(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any] | None = None,
) -> None:
    run_inference(model_uri=model_uri, input_images=input_images, inference_params=inference_params or {})
