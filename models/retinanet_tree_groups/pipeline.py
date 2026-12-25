"""retinanet-tree-groups: a RetinaNet that finds trees and tree groups, fine-tuned, scored and exported by the
MIT-licensed `fair_trees` library; this module only adapts fAIr's step contract to it. Library and torch imports
stay inside the functions, so that importing this module needs neither."""

import json
import os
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

from .predict import INFERENCE_DEFAULTS, WINDOWS_M
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

# The item's fair:split_spec description.
SPLIT_DESCRIPTION = (
    "Spatial block split on the OAM-x-y-z chip names: chips are grouped into square blocks of block_size tiles at "
    "the lowest zoom present, and whole blocks go to val in a random order (seed 42) until about val_ratio of the "
    "chips are in val; at least one block stays in train. Neighbouring chips share canopy and trees cut at chip "
    "borders, so they stay on one side. "
    "Chips must be named OAM-x-y-z.tif; chips with other names are not read."
)


def _device() -> str:
    if os.environ.get("FAIR_FORCE_CPU", "").lower() in {"1", "true", "yes", "on"}:
        return "cpu"
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _serving_params() -> Any:
    from fair_trees.params import InferenceParams

    return InferenceParams(**INFERENCE_DEFAULTS, **WINDOWS_M)


def _chips_dir(dataset_chips: dict[str, str]) -> Path:
    return resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")


def _chip_names(chips_dir: Path) -> list[str]:
    """The chips the library reads: `.tif`/`.tiff` named `OAM-x-y-z`, so the split counts no other file."""
    from fair_trees.georef import parse_oam_name

    return sorted(
        p.name for p in chips_dir.iterdir() if p.suffix.lower() in (".tif", ".tiff") and parse_oam_name(p.name)
    )


def _labels_file(dataset_labels: str) -> Path:
    if dataset_labels.lower().endswith((".geojson", ".json")):
        return resolve_path(dataset_labels)
    found = sorted(resolve_directory(dataset_labels, "*.geojson").glob("*.geojson"))
    if len(found) != 1:
        raise ValueError(f"expected exactly one labels GeoJSON under {dataset_labels}, found {len(found)}")
    return found[0]


def _start_weights(base_model_weights: str, directory: Path) -> Path:
    """The base checkpoint, alone in `directory`: fine_tune takes thresholds.json and windows.json beside the
    start weights as theirs, and fAIr's download cache could hold stray ones beside the cached file."""
    directory.mkdir()
    weights = directory / "base.pt"
    weights.symlink_to(resolve_path(base_model_weights).resolve())
    return weights


def _scores(run_fn: Any, regions: list[Any]) -> dict[str, Any]:
    """Per-class precision, recall, F1 and label count of `run_fn` on `regions`, at the serving settings."""
    from fair_trees.evaluate import class_scores

    scores: dict[str, Any] = {}
    for name, score in class_scores(run_fn, regions, _serving_params()).items():
        scores |= {
            f"precision_{name}": round(float(score.precision), 4),
            f"recall_{name}": round(float(score.recall), 4),
            f"f1_{name}": round(float(score.f1), 4),
            f"val_{name}s": int(score.labels),
        }
    return scores


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    """Spatial block split of the chips on their OAM tile coordinates (`fair_trees.dataset.spatial_split`)."""
    from fair_trees.dataset import spatial_split
    from fair_trees.params import parse_split_params

    cfg = parse_split_params(hyperparameters)
    chip_names = _chip_names(_chips_dir(dataset_chips))
    if not chip_names:
        raise FileNotFoundError(f"no OAM-x-y-z.tif chips found at {dataset_chips[IMAGE_INPUT]}")
    train_names, val_names = spatial_split(chip_names, cfg.val_ratio, cfg.split_seed, block_size=cfg.block_size)
    if not train_names or not val_names:
        raise ValueError(
            f"the spatial split put {len(train_names)} chips in train and {len(val_names)} in validation with "
            f"block_size {cfg.block_size}: validation and promotion need both. "
            "Use a larger area or a smaller block_size."
        )

    info = {
        "strategy": "spatial",
        "val_ratio": len(val_names) / len(chip_names),  # the share the split gave: whole blocks move
        "seed": cfg.split_seed,
        "block_size": cfg.block_size,
        "train_count": len(train_names),
        "val_count": len(val_names),
        "description": SPLIT_DESCRIPTION,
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
) -> tuple[
    Annotated[bytes, "trained_model_artifact"],
    Annotated[dict[str, Any], "serving_metadata"],
    Annotated[dict[str, Any], "point_crowns"],
]:
    """Fine-tune on the train chips with `fair_trees.train.fine_tune`, validating on the val chips, and log the
    train and val loss (classification + box regression) of each epoch.

    When fewer than half of the tree points have a usable diameter, the library first sizes the bare points
    by the start model's own detections (per-tree crowns) and trains on those labels, with ignore zones.

    Returns the best epoch's state dict (`best.pt` bytes), the thresholds and windows `export_onnx` writes
    into the model, and the sized labels, ignore zones and sizing stats (`labels`, `ignore`, `stats`; empty
    when no point was sized) that `evaluate_model` scores against: steps run in separate pods, so they travel
    as artifacts, not as files.
    """
    import mlflow
    from fair_trees.params import CLASSES
    from fair_trees.train import fine_tune

    chips_dir = _chips_dir(dataset_chips)

    def log_epoch(metrics: dict[str, float], epoch: int) -> None:
        for key, value in metrics.items():
            mlflow.log_metric(key, value, step=epoch)  # ty: ignore[possibly-missing-attribute]

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        weights = _start_weights(base_model_weights, work / "start")
        with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
            result = fine_tune(
                [chips_dir / name for name in split_info["train_chip_names"]],
                [chips_dir / name for name in split_info["val_chip_names"]],
                _labels_file(dataset_labels),
                {**hyperparameters, "num_classes": num_classes},
                weights=weights,
                out_dir=work / "run",
                on_epoch_end=log_epoch,
                val_params=_serving_params(),
                num_workers=0,  # the pods' /dev/shm is 64 MB, too small for DataLoader workers
                device=_device(),
                tmp_dir=work / "staging",
                point_crowns=True,  # the library sizes points only when fewer than half have a diameter
            )
        log_loss_history(
            [row["train/loss_cls"] + row["train/loss_reg"] for row in result.history],
            [row["val/loss_cls"] + row["val/loss_reg"] for row in result.history],
        )
        # fAIr sends a threshold with every request, so the model carries the item's default for each class.
        default = INFERENCE_DEFAULTS["confidence_threshold"]
        serving_metadata = {
            "thresholds": {name: default for name in CLASSES[:num_classes]},
            "windows": dict(WINDOWS_M),
        }
        point_crowns: dict[str, Any] = {}
        if result.point_crowns is not None:
            point_crowns = {
                key: json.loads((result.point_crowns / name).read_text())
                for key, name in (("labels", "labels.geojson"), ("ignore", "ignore.geojson"), ("stats", "stats.json"))
            }
        return result.best_checkpoint.read_bytes(), serving_metadata, point_crowns


@step
def evaluate_model(
    trained_model: bytes,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    class_names: list[str] | None = None,
    point_crowns: dict[str, Any] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Per-class precision, recall and F1 on the val chips, at the settings fAIr serves the model with, for the
    fine-tuned model and, as its baseline, the base model.

    Both are scored against the labels training used: `train_model`'s sized labels and ignore zones when it
    sized the tree points, else the dataset's labels file.

    The torch models run here, not the exported ONNX: `fair_trees.evaluate` slides the serving windows over each
    val mosaic and decodes with the serving parameters (threshold, overlap, edge band, group merge) and decode
    path, then matches boxes one-to-one (Hungarian on the pairs with IoU > 0.4) against the labels of that class;
    tree labels and tree predictions inside a labelled tree group are not scored. Counts are pooled over the chips.
    """
    import torch
    from fair_trees.dataset import load_fair_dataset
    from fair_trees.train import build_model, torch_run_fn

    chips_dir = _chips_dir(dataset_chips)
    device = torch.device(_device())
    with tempfile.TemporaryDirectory() as tmp:
        # The regions read their label and ignore files while they are scored, so both stay until then.
        labels_path, ignore_path = _labels_file(dataset_labels), None
        if point_crowns:
            labels_path, ignore_path = Path(tmp) / "labels.geojson", Path(tmp) / "ignore.geojson"
            labels_path.write_text(json.dumps(point_crowns["labels"]))
            ignore_path.write_text(json.dumps(point_crowns["ignore"]))
        regions = load_fair_dataset(
            [chips_dir / name for name in split_info["val_chip_names"]],
            labels_path,
            split="val",
            ignore_path=ignore_path,
        )
        metrics = _scores(torch_run_fn(build_model(trained_model, trainable_layers=0).eval(), device), regions)
        base = build_model(_start_weights(base_model_weights, Path(tmp) / "base"), trainable_layers=0).eval()
        log_baseline_metrics(_scores(torch_run_fn(base, device), regions))
    log_evaluation_results(metrics)
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(
    trained_model: bytes,
    hyperparameters: dict[str, Any],
    serving_metadata: dict[str, Any],
) -> Annotated[bytes, "onnx_model"]:
    """The raw network (`images` -> `cls_logits`, `bbox_regression`) via `fair_trees.export.export_onnx_bytes`,
    which checks it with `onnx.checker`; the thresholds and windows go into the model's metadata."""
    from fair_trees.export import export_onnx_bytes
    from fair_trees.train import build_model

    return export_onnx_bytes(
        build_model(trained_model, trainable_layers=0).eval(),
        thresholds=serving_metadata["thresholds"],
        windows=serving_metadata["windows"],
    )


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    # 16-tile blocks sharing 4 tiles: about 150 m at zoom 20, wider than a 120 m group window; at zoom 21 the overlap
    # (about 75 m) is narrower than that window.
    return predict_in_blocks(predict, load_session(model_uri), input_images, inference_params, block_size=16, stride=12)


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
    trained_model, serving_metadata, point_crowns = train_model(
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
        point_crowns=point_crowns,
    )
    export_onnx(trained_model=trained_model, hyperparameters=hyperparameters, serving_metadata=serving_metadata)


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
