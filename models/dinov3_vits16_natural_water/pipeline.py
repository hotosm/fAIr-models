"""dinov3-vits16-natural-water: semantic segmentation of natural water bodies (lakes, ponds, rivers, reservoirs) from
RGB aerial and satellite imagery under 1 m.

A DINOv3 ViT-S/16 encoder (last 4 blocks fine-tuned at 0.1x the learning rate) feeds a fixed multi-scale neck and an
UPerNet decoder with mask, boundary and signed-distance heads (net.py). Fine-tuning follows the R5 recipe: base
geometric augmentation only, edge-weighted mask loss, EMA weights, best epoch by val IoU, and the base weights kept if
no epoch beats them (train.py). See README.md.
"""

import tempfile
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history

from .predict import DEFAULT_PARAMS
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

MODEL_NAME = "dinov3-vits16-natural-water"
NUM_CLASSES = 2  # background, water
DEFAULT_HYPERPARAMETERS: dict[str, Any] = {
    "epochs": 40,
    "early_stop_patience": 15,
    "batch_size": 8,
    "learning_rate": 1e-3,
    "val_ratio": 0.2,
    "split_seed": 42,
    "block_size": 4,
}


def _hp(hyperparameters: dict[str, Any], key: str) -> Any:
    return hyperparameters.get(key, DEFAULT_HYPERPARAMETERS[key])


def _chips_dir(dataset_chips: dict[str, str]) -> Path:
    return Path(resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*"))


def _labels(dataset_labels: str) -> Any:
    from . import data

    return data.Labels(data.read_labels(data.labels_file(Path(resolve_directory(dataset_labels, "*.geojson")))))


def _held_out(split_info: dict[str, Any]) -> list[str]:
    """The test chips when the split has them, otherwise val."""
    return split_info.get("test_chip_names") or split_info["val_chip_names"]


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    """Spatial split: chips named OAM-x-y-z are grouped into blocks of block_size x block_size tiles, and whole blocks
    go to val until val_ratio of the chips are there. Other names, or a single block, fall back to a seeded random
    split of the chips."""
    import random
    import re

    from . import data

    val_ratio = float(_hp(hyperparameters, "val_ratio"))
    seed = int(_hp(hyperparameters, "split_seed"))
    block_size = int(_hp(hyperparameters, "block_size"))
    names = [p.name for p in data.chip_paths(_chips_dir(dataset_chips))]
    if len(names) < 2:
        raise ValueError(f"need at least 2 chips to split, got {len(names)}")
    want = max(1, round(len(names) * val_ratio))

    blocks: dict[Any, list[str]] = {}
    for name in names:
        m = re.match(r"OAM-(\d+)-(\d+)-(\d+)", name)
        key = (int(m[1]) // block_size, int(m[2]) // block_size, int(m[3])) if m else None
        blocks.setdefault(key, []).append(name)
    rng = random.Random(seed)
    if None not in blocks and len(blocks) > 1:
        strategy = "spatial"
        order = sorted(blocks)
        rng.shuffle(order)
        val: list[str] = []
        for key in order[:-1]:  # the last block stays in train
            if len(val) >= want:
                break
            val += blocks[key]
    else:
        strategy = "random"
        shuffled = sorted(names)
        rng.shuffle(shuffled)
        val = shuffled[: min(want, len(names) - 1)]
    val_set = set(val)
    train = [n for n in names if n not in val_set]

    info = {
        "strategy": strategy,
        "val_ratio": len(val) / len(names),
        "seed": seed,
        "block_size": block_size,
        "train_count": len(train),
        "val_count": len(val),
        "train_chip_names": train,
        "val_chip_names": sorted(val_set),
        "description": (
            "Whole blocks of block_size x block_size OAM tiles go to val until val_ratio of the chips are there"
            if strategy == "spatial"
            else "Seeded random split of the chips (no OAM-x-y-z names, or a single block)"
        ),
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
    """Fine-tune on the train split with the R5 recipe and return the full checkpoint: the best epoch by val IoU, or
    the base weights if no epoch beats them."""
    import mlflow

    from . import net, train

    if num_classes != NUM_CLASSES:
        raise ValueError(f"{MODEL_NAME} segments water against background ({NUM_CLASSES} classes), got {num_classes}")
    chips_dir, labels = _chips_dir(dataset_chips), _labels(dataset_labels)
    model = net.load(resolve_path(base_model_weights))
    train_items = train.samples(chips_dir, split_info["train_chip_names"], labels)
    val_items = train.samples(chips_dir, split_info["val_chip_names"], labels)

    def on_epoch(epoch: int, train_loss: float, val_loss: float, val_iou: float) -> None:
        mlflow.log_metric("train_loss", train_loss, step=epoch)  # ty: ignore[possibly-missing-attribute]
        mlflow.log_metric("val_loss", val_loss, step=epoch)  # ty: ignore[possibly-missing-attribute]
        mlflow.log_metric("val_iou", val_iou, step=epoch)  # ty: ignore[possibly-missing-attribute]

    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        result = train.fit(
            model,
            train_items,
            val_items,
            epochs=int(_hp(hyperparameters, "epochs")),
            batch_size=int(_hp(hyperparameters, "batch_size")),
            learning_rate=float(_hp(hyperparameters, "learning_rate")),
            patience=int(_hp(hyperparameters, "early_stop_patience")),
            seed=int(split_info["seed"]),
            on_epoch=on_epoch,
        )
    log_metadata(metadata={"fair/finetune": result.summary()})
    if not result.improved:
        log_metadata(metadata={"fair/finetune_reverted_to_baseline": True})
    log_loss_history(result.train_loss, result.val_loss)
    return net.to_bytes(model.cpu())


@step
def evaluate_model(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    num_classes: int = NUM_CLASSES,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Polygon precision, recall and F1, and pixel IoU, precision, recall, F1 and boundary IoU, on the test split (val
    when there is none), at the default inference parameters, for the fine-tuned model and, as its baseline, the base
    model."""
    from . import net, train

    chips_dir, labels = _chips_dir(dataset_chips), _labels(dataset_labels)
    items = train.samples(chips_dir, _held_out(split_info), labels)
    settings = (float(DEFAULT_PARAMS["confidence_threshold"]), int(DEFAULT_PARAMS["min_area_px"]))
    batch_size = int(_hp(hyperparameters, "batch_size"))
    metrics = train.evaluate(net.from_bytes(trained_model, train.device()), items, *settings, batch_size)
    log_evaluation_results(metrics)
    base = net.load(resolve_path(base_model_weights), train.device())
    log_baseline_metrics(train.evaluate(base, items, *settings, batch_size))
    return metrics


@step
def tune_threshold(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
) -> Annotated[dict[str, Any], "recommended_inference_params"]:
    """The confidence threshold from 0.30-0.70 with the highest IoU on the train chips. It is returned only if it beats
    the default threshold on val; otherwise nothing is recommended."""
    from . import net, targets, train

    chips_dir, labels = _chips_dir(dataset_chips), _labels(dataset_labels)
    batch_size = int(_hp(hyperparameters, "batch_size"))
    model = net.from_bytes(trained_model, train.device())
    train_items = train.samples(chips_dir, split_info["train_chip_names"], labels)
    probs, gt, valid, _ = train.predict_probs(model, train_items, batch_size)
    best, _ = targets.pick_threshold(probs, gt, valid)

    val_items = train.samples(chips_dir, split_info["val_chip_names"], labels)
    probs, gt, valid, _ = train.predict_probs(model, val_items, batch_size)
    default = float(DEFAULT_PARAMS["confidence_threshold"])
    default_iou = targets.scores(*targets.counts(probs >= default, gt, valid))["iou"]
    best_iou = targets.scores(*targets.counts(probs >= best, gt, valid))["iou"]
    log_metadata(
        metadata={
            "fair/tune_threshold": {
                "default": default,
                "default_iou": default_iou,
                "best": best,
                "best_iou": best_iou,
            }
        }
    )
    return {"confidence_threshold": best} if best_iou > default_iou else {}


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(
    trained_model: bytes,
    hyperparameters: dict[str, Any],
    num_classes: int = NUM_CLASSES,
) -> Annotated[bytes, "onnx_model"]:
    """`image` float32 (B, 3, 256, 256), ImageNet-normalised -> `water_prob` float32 (B, 1, 256, 256), opset 18."""
    from . import net

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.onnx"
        net.export_onnx(net.from_bytes(trained_model), path)
        return path.read_bytes()


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    return predict(load_session(model_uri), input_images, inference_params)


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
    tune_threshold(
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
