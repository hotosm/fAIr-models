"""ltdetr-pothole: LT-DETR pothole detector for drone orthophotos, delegating training and inference to the
`pothole_detr` package."""

import json
import random
import tempfile
from collections import defaultdict
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.inference import predict_in_blocks
from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history

from .predict import POTHOLE_VALUE
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

MODEL_NAME = "ltdetr-pothole"
BLOCK_SIZE = 8
EFFECTIVE_BATCH_SIZE = 32
METRIC_KEYS = {"f2": "f2", "precision": "precision", "recall": "recall", "map25": "average_precision"}

TileBlock = tuple[int, int, int]


def _config(hyperparameters: dict[str, Any], seed: int) -> Any:
    """The package's released settings with fAIr's fine-tuning hyperparameters applied."""
    from pothole_detr.config import load

    batch_size = int(hyperparameters["batch_size"])
    if EFFECTIVE_BATCH_SIZE % batch_size:
        raise ValueError(f"batch_size must divide {EFFECTIVE_BATCH_SIZE}, got {batch_size}")
    return load(
        overrides=[
            f"finetune.epochs={int(hyperparameters['epochs'])}",
            f"finetune.learning_rate={float(hyperparameters['learning_rate'])}",
            f"finetune.batch_size={batch_size}",
            f"finetune.accumulation={EFFECTIVE_BATCH_SIZE // batch_size}",
            f"finetune.seed={seed}",
            # Worker batches pass through /dev/shm, which training containers keep at 64 MB.
            "finetune.num_workers=0",
        ]
    )


@contextmanager
def _model_file(checkpoint: bytes) -> Generator[Path]:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.pt"
        path.write_bytes(checkpoint)
        yield path


def _labels_file(dataset_labels: str) -> Path:
    """The one labels GeoJSON, checked to hold only pothole polygons."""
    files = sorted(resolve_directory(dataset_labels, "*.geojson").glob("*.geojson"))
    if len(files) != 1:
        raise ValueError(f"expected one labels GeoJSON in {dataset_labels}, found {len(files)}")
    features = json.loads(files[0].read_text())["features"]
    values = {feature["properties"].get("label") for feature in features}
    if values != {POTHOLE_VALUE}:
        raise ValueError(f"labels must all carry label={POTHOLE_VALUE} (pothole), got {sorted(values, key=str)}")
    geometries = {feature["geometry"]["type"] for feature in features}
    if geometries != {"Polygon"}:
        raise ValueError(f"labels must be polygons, got {sorted(geometries)}")
    return files[0]


def _tile_blocks(chip_names: list[str]) -> dict[TileBlock, list[str]]:
    blocks: dict[TileBlock, list[str]] = defaultdict(list)
    for name in sorted(chip_names):
        x, y, zoom = (int(part) for part in Path(name).stem.split("-")[-3:])
        blocks[(x // BLOCK_SIZE, y // BLOCK_SIZE, zoom)].append(name)
    return blocks


def _labelled(block: TileBlock, label_bounds: list[tuple[float, float, float, float]]) -> bool:
    import mercantile

    block_x, block_y, zoom = block
    west, north = mercantile.ul(block_x * BLOCK_SIZE, block_y * BLOCK_SIZE, zoom)
    east, south = mercantile.ul((block_x + 1) * BLOCK_SIZE, (block_y + 1) * BLOCK_SIZE, zoom)
    return any(w < east and e > west and s < north and n > south for w, s, e, n in label_bounds)


def _coco_split(chips: Path, labels: Path, chip_names: list[str], folder: Path, config: Any) -> Path:
    """COCO windows of the named chips, one mosaic per tile block; returns the annotations file."""
    from pothole_detr.data import label_boxes, polygon_rings, read_image
    from pothole_detr.finetune import write_coco

    rings, sources = polygon_rings(labels), []
    for names in _tile_blocks(chip_names).values():
        image = read_image([chips / name for name in names], config.tiling)
        sources.append((image, label_boxes(rings, image)))
    return write_coco(sources, folder, config.tiling, config.evaluation.min_visible)


def _held_out(labelled: list[TileBlock], count: int, seed: int) -> set[TileBlock]:
    """The `count` labelled blocks nearest a seeded random one, so validation is one compact stretch of ground."""
    start_x, start_y, _ = random.Random(seed).choice(labelled)
    return set(sorted(labelled, key=lambda block: (block[0] - start_x) ** 2 + (block[1] - start_y) ** 2)[:count])


def _touches(block: TileBlock, others: set[TileBlock]) -> bool:
    x, y, zoom = block
    return any((x + dx, y + dy, zoom) in others for dx in (-1, 0, 1) for dy in (-1, 0, 1))


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    """Seeded spatial split of the labelled 8 x 8 tile blocks into a compact val stretch and train, one block apart."""
    chips = resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")
    blocks = _tile_blocks([path.name for path in chips.glob("OAM-*.tif")])
    label_bounds = []
    for feature in json.loads(_labels_file(dataset_labels).read_text())["features"]:
        longitudes, latitudes = zip(*feature["geometry"]["coordinates"][0], strict=True)
        label_bounds.append((min(longitudes), min(latitudes), max(longitudes), max(latitudes)))
    labelled = [block for block in sorted(blocks) if _labelled(block, label_bounds)]
    if not labelled:
        raise ValueError("no tile block touches a label")
    val_ratio = float(hyperparameters["val_ratio"])
    seed = int(hyperparameters["split_seed"])
    val_count = max(1, round(len(labelled) * val_ratio))
    val_blocks = _held_out(labelled, val_count, seed)
    train_blocks = [block for block in labelled if block not in val_blocks and not _touches(block, val_blocks)]
    if not train_blocks:
        raise ValueError(f"val_ratio={val_ratio} leaves no labelled block for train out of {len(labelled)}")
    info: dict[str, Any] = {
        "strategy": "spatial",
        "val_ratio": val_ratio,
        "seed": seed,
        "description": f"Whole {BLOCK_SIZE} x {BLOCK_SIZE} tile blocks that touch a label: the ones nearest a seeded "
        "block form val, and train takes the rest except blocks bordering val; blocks without labels are left out.",
        "train_chip_names": [name for block in train_blocks for name in blocks[block]],
        "val_chip_names": [name for block in sorted(val_blocks) for name in blocks[block]],
    }
    info["train_count"] = len(info["train_chip_names"])
    info["val_count"] = len(info["val_chip_names"])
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
    """Fine-tune with a frozen backbone; ships the base checkpoint unless val F2 improves."""
    from pothole_detr.finetune import finetune, loss_history

    if num_classes != 1:
        raise ValueError(f"{MODEL_NAME} detects one class, got num_classes={num_classes}")
    chips = resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")
    labels = _labels_file(dataset_labels)
    base = resolve_path(base_model_weights)
    config = _config(hyperparameters, int(split_info["seed"]))
    with (
        tempfile.TemporaryDirectory() as directory,
        mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id),
    ):
        work = Path(directory)
        train = _coco_split(chips, labels, split_info["train_chip_names"], work / "train", config)
        val = _coco_split(chips, labels, split_info["val_chip_names"], work / "val", config)
        kept, _ = finetune(base, train, val, work / "run", config)
        log_loss_history(*loss_history(work / "run"))
        if kept == base:
            log_metadata(metadata={"fair/finetune_reverted_to_baseline": True})
        return kept.read_bytes()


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
    """F2, precision, recall at the best threshold and mAP, matching at `evaluation.match_iou` on the val windows."""
    from pothole_detr.finetune import evaluate

    chips = resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")
    config = _config(hyperparameters, int(split_info["seed"]))
    with tempfile.TemporaryDirectory() as directory, _model_file(trained_model) as model:
        annotations = _coco_split(
            chips, _labels_file(dataset_labels), split_info["val_chip_names"], Path(directory) / "val", config
        )
        trained = evaluate(model, annotations, config.evaluation)
        baseline = evaluate(resolve_path(base_model_weights), annotations, config.evaluation)
    metrics = {key: getattr(trained, field) for key, field in METRIC_KEYS.items()}
    log_evaluation_results(metrics)
    log_baseline_metrics({key: getattr(baseline, field) for key, field in METRIC_KEYS.items()})
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: bytes) -> Annotated[bytes, "onnx_model"]:
    """Single-file fp32 ONNX with input `images` and outputs `logits` and `boxes`."""
    import onnx
    from pothole_detr.finetune import export_onnx as export_model

    with tempfile.TemporaryDirectory() as directory, _model_file(trained_model) as model:
        path = Path(directory) / "model.onnx"
        export_model(model, path)
        onnx.save(onnx.load(str(path)), str(path), save_as_external_data=False)
        onnx.checker.check_model(str(path))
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
    )
    export_onnx(trained_model=trained)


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
