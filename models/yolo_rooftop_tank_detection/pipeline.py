"""yolo-rooftop-tank-detection: YOLO26s detector for rooftop water tanks in VHR RGB aerial imagery.

Training follows the original research scripts: label polygons (rotated boxes) are clipped to each chip and
turned into axis-aligned YOLO boxes, and chips are split into train/val/test by spatial blocks of OAM tile
coordinates so neighbouring chips never straddle splits. Prediction lives in `predict.py`.
"""

import csv
import hashlib
import os
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.stac.inputs import IMAGE_INPUT
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics

from .predict import CLASS_VALUE, MODEL_INPUT_SIZE, chip_paths, read_rgb
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

CLASS_NAMES = ("rooftop_tank",)
OAM_NAME = re.compile(r"^OAM-(\d+)-(\d+)-(\d+)$")
SPLITS = ("train", "val", "test")
BLOCK_SIZE = 8  # side, in tiles, of a spatial block that stays in one split
MIN_BOX_VISIBILITY = 0.3  # share of a label's area that must lie on a chip to become a box there
WEIGHT_DECAY = 0.0005
# YOLO26 defaults to its NMS-free head, whose (1, 300, 6) output `postprocess` can't read. The published weights use
# the raw (1, 4 + classes, anchors) head, so training, scoring and export all turn the NMS-free head off.
END2END = False
PATIENCE = 30  # epochs without validation improvement before training stops


# --------------------------------------------------------------------------------------------------------------
# Dataset: spatial block split + polygon -> YOLO box labels
# --------------------------------------------------------------------------------------------------------------


def _get_device() -> str:
    if os.environ.get("FAIR_FORCE_CPU", "").lower() in {"1", "true", "yes", "on"}:
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _download_checkpoint(url: str) -> Path:
    if "://" not in url:
        return Path(url)
    from upath import UPath

    local_path = Path(tempfile.mkdtemp()) / (UPath(url).name or "weights.pt")
    local_path.write_bytes(UPath(url).read_bytes())
    return local_path


def _oam_tile(name: str) -> tuple[int, int, int]:
    """`OAM-<x>-<y>-<z>` chip name -> (x, y, z) tile coordinates."""
    match = OAM_NAME.match(Path(name).stem)
    if match is None:
        raise ValueError(f"chip '{name}' is not named OAM-<x>-<y>-<z>.tif; the spatial split needs tile coordinates")
    x, y, z = (int(v) for v in match.groups())
    return x, y, z


def spatial_block_split(
    chip_names: list[str],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    block_size: int,
) -> tuple[dict[str, list[str]], int]:
    """Group chips into `block_size` x `block_size` tile blocks, then hand whole blocks to the split furthest below
    its target share (greedy, seeded block order). Every split with a non-zero ratio gets at least one block.

    A dataset too small to fill every split at `block_size` is split with the block size halved until it fits;
    returns the splits and the block size actually used.
    """
    if not 0.0 < val_ratio < 1.0 or not 0.0 <= test_ratio < 1.0 or val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio must be in (0, 1), test_ratio in [0, 1), and their sum below 1")
    targets = {"train": 1.0 - val_ratio - test_ratio, "val": val_ratio, "test": test_ratio}
    active = [s for s in SPLITS if targets[s] > 0]
    tiles = {name: _oam_tile(name) for name in sorted(chip_names)}

    while True:
        blocks: dict[tuple[int, int], list[str]] = defaultdict(list)
        for name, (x, y, _) in tiles.items():
            blocks[(x // block_size, y // block_size)].append(name)
        if len(blocks) >= len(active) or block_size == 1:
            break
        block_size //= 2
    if len(blocks) < len(active):
        raise ValueError(f"{len(chip_names)} chip(s) cannot fill the {len(active)} splits {active}; add chips")

    keys = sorted(blocks)
    random.Random(seed).shuffle(keys)
    total = len(chip_names)
    counts: Counter[str] = Counter()
    split_names: dict[str, list[str]] = {s: [] for s in SPLITS}
    for i, key in enumerate(keys):
        empty = [s for s in active if counts[s] == 0]
        remaining = len(keys) - i
        # reserve the last blocks for splits that are still empty
        pool = empty if empty and remaining <= len(empty) else active
        split = min(pool, key=lambda s: counts[s] / (targets[s] * total))
        split_names[split].extend(blocks[key])
        counts[split] += len(blocks[key])
    return {s: sorted(names) for s, names in split_names.items()}, block_size


def _read_labels(labels_href: str) -> Any:
    import geopandas as gpd

    from fair.utils.data import resolve_directory, resolve_path

    if labels_href.endswith((".geojson", ".json", ".gpkg")):
        path = resolve_path(labels_href)
    else:
        root = resolve_directory(labels_href)
        files = sorted([*root.rglob("*.geojson"), *root.rglob("*.gpkg"), *root.rglob("*.json")])
        if not files:
            raise FileNotFoundError(f"no label GeoJSON/GeoPackage found under {labels_href}")
        if len(files) > 1:
            names = ", ".join(str(f.relative_to(root)) for f in files)
            raise ValueError(f"expected one label file under {labels_href}, found {len(files)}: {names}")
        path = files[0]
    labels = gpd.read_file(path)
    if labels.crs is None:
        labels = labels.set_crs("EPSG:4326")
    if "label" in labels.columns:  # fAIr sets `label` to the matched class value at fine-tune time
        labels = labels[labels["label"] == CLASS_VALUE]
    labels = labels[labels.geometry.notna() & ~labels.geometry.is_empty]
    labels = labels[labels.geom_type.isin(["Polygon", "MultiPolygon"])]
    return labels.reset_index(drop=True)


def chip_boxes(chip_path: Path, labels: Any, min_visibility: float) -> list[tuple[float, float, float, float]]:
    """Label polygons on one chip -> normalised YOLO `(cx, cy, w, h)` boxes.

    Each polygon is clipped to the chip; it is kept when at least `min_visibility` of its area lies on the chip,
    and its box is the pixel extent of the clipped part.
    """
    import rasterio
    from shapely.affinity import affine_transform
    from shapely.geometry import box

    with rasterio.open(chip_path) as src:
        transform, width, height, crs = src.transform, src.width, src.height, src.crs
    chip_labels = labels.to_crs(crs) if crs is not None and labels.crs != crs else labels
    inv = ~transform
    to_pixels = [inv.a, inv.b, inv.d, inv.e, inv.c, inv.f]
    frame = box(0, 0, width, height)

    candidates = chip_labels
    if len(chip_labels):
        chip_extent = box(*rasterio.transform.array_bounds(height, width, transform))
        candidates = chip_labels.iloc[chip_labels.sindex.query(chip_extent)]
    boxes: list[tuple[float, float, float, float]] = []
    for geom in candidates.geometry:
        pixel_geom = affine_transform(geom, to_pixels)
        if pixel_geom.area <= 0:
            continue
        clipped = pixel_geom.intersection(frame)
        if clipped.is_empty or clipped.area / pixel_geom.area < min_visibility:
            continue
        x0, y0, x1, y1 = clipped.bounds
        if x1 - x0 < 1.0 or y1 - y0 < 1.0:
            continue
        boxes.append(((x0 + x1) / 2 / width, (y0 + y1) / 2 / height, (x1 - x0) / width, (y1 - y0) / height))
    return boxes


def _dataset_cache_dir(chips_path: str, labels_path: str, split_key: str) -> Path:
    key = hashlib.sha256(f"{chips_path}|{labels_path}|{split_key}".encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"yolo_rooftop_tanks_{key}"


def _write_chip_png(chip_path: Path, out_path: Path) -> None:
    from PIL import Image

    Image.fromarray(read_rgb(chip_path), mode="RGB").save(out_path)


def build_yolo_dataset(chips_dir: Path, labels_href: str, split_info: dict[str, Any]) -> Path:
    """Write the ultralytics detect layout (`images/<split>`, `labels/<split>`, `data.yaml`) for `split_info`."""
    split_key = "|".join(f"{s}:{','.join(split_info[f'{s}_chip_names'])}" for s in SPLITS)
    yolo_dir = _dataset_cache_dir(str(chips_dir), labels_href, f"{split_key}|{split_info['min_box_visibility']}")
    data_yaml = yolo_dir / "data.yaml"
    if data_yaml.exists():
        return yolo_dir
    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)

    labels = _read_labels(labels_href)
    for split in SPLITS:
        (yolo_dir / "images" / split).mkdir(parents=True)
        (yolo_dir / "labels" / split).mkdir(parents=True)
        for name in split_info[f"{split}_chip_names"]:
            chip = chips_dir / name
            stem = Path(name).stem
            _write_chip_png(chip, yolo_dir / "images" / split / f"{stem}.png")
            boxes = chip_boxes(chip, labels, split_info["min_box_visibility"])
            lines = [f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in boxes]
            (yolo_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    test_split = "test" if split_info["test_chip_names"] else "val"
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    data_yaml.write_text(
        f"path: {yolo_dir}\ntrain: images/train\nval: images/val\ntest: images/{test_split}\n\nnames:\n{names}\n"
    )
    return yolo_dir


def _resolve_yolo_dir(dataset_chips: dict[str, str], dataset_labels: str, split_info: dict[str, Any]) -> Path:
    """Rebuild the YOLO dataset from `split_info` so isolated step containers need no shared temp files."""
    from fair.utils.data import resolve_directory

    chips_dir = resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")
    return build_yolo_dataset(chips_dir, dataset_labels, split_info)


def _restore_checkpoint(trained_model: Any) -> Any:
    from ultralytics import YOLO

    if isinstance(trained_model, YOLO):
        return trained_model
    if isinstance(trained_model, bytes):
        checkpoint = Path(tempfile.mkdtemp()) / "best.pt"
        checkpoint.write_bytes(trained_model)
        return YOLO(str(checkpoint), task="detect")
    return YOLO(str(trained_model), task="detect")


def _log_yolo_loss_history(save_dir: Path) -> None:
    from fair.zenml.metrics import log_loss_history

    results_csv = save_dir / "results.csv"
    train_losses: list[float] = []
    val_losses: list[float] = []
    with results_csv.open() as f:
        for row in csv.DictReader(f):
            row = {k.strip(): v.strip() for k, v in row.items()}
            train_keys = [k for k in row if k.startswith("train/") and k.endswith("_loss")]
            val_keys = [k for k in row if k.startswith("val/") and k.endswith("_loss")]
            if not train_keys or not val_keys:
                raise ValueError(f"{results_csv} has no train and val loss columns")
            train_losses.append(sum(float(row[k]) for k in train_keys))
            val_losses.append(sum(float(row[k]) for k in val_keys))
    if not train_losses:
        raise ValueError(f"{results_csv} has no epochs")
    import mlflow

    for epoch, (tl, vl) in enumerate(zip(train_losses, val_losses, strict=True)):
        mlflow.log_metric("train_loss", tl, step=epoch)  # ty: ignore[possibly-missing-attribute]
        mlflow.log_metric("val_loss", vl, step=epoch)  # ty: ignore[possibly-missing-attribute]
    log_loss_history(train_losses, val_losses)


# --------------------------------------------------------------------------------------------------------------
# Training steps
# --------------------------------------------------------------------------------------------------------------


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    """Spatial block split of OAM chips into train/val/test; empty train chips are set aside."""
    from fair.utils.data import resolve_directory

    val_ratio = float(hyperparameters.get("val_ratio", 0.2))
    test_ratio = float(hyperparameters.get("test_ratio", 0.1))
    seed = int(hyperparameters.get("split_seed", 42))

    chips_dir = resolve_directory(dataset_chips[IMAGE_INPUT], "*.tif*")
    chip_names = [p.name for p in chip_paths(chips_dir)]
    if not chip_names:
        raise FileNotFoundError(f"no .tif chips found at {dataset_chips[IMAGE_INPUT]}")
    splits, block_size = spatial_block_split(chip_names, val_ratio, test_ratio, seed, BLOCK_SIZE)

    labels = _read_labels(dataset_labels)
    box_counts = {name: len(chip_boxes(chips_dir / name, labels, MIN_BOX_VISIBILITY)) for name in chip_names}
    # Empty train chips are more likely missed labels than true negatives; they would teach the model to
    # ignore real tanks. Val/test keep them so the metrics still see empty roofs.
    set_aside = [n for n in splits["train"] if box_counts[n] == 0]
    splits["train"] = [n for n in splits["train"] if box_counts[n] > 0]
    if not splits["train"]:
        raise ValueError("no labelled chips in the train split: check that the labels overlap the chips")

    info: dict[str, Any] = {
        "strategy": "spatial",
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
        "block_size": block_size,
        "min_box_visibility": MIN_BOX_VISIBILITY,
        "train_count": len(splits["train"]),
        "val_count": len(splits["val"]),
        "test_count": len(splits["test"]),
        "train_boxes": sum(box_counts[n] for n in splits["train"]),
        "val_boxes": sum(box_counts[n] for n in splits["val"]),
        "test_boxes": sum(box_counts[n] for n in splits["test"]),
        "empty_train_chips_set_aside": len(set_aside),
        "description": (
            f"Spatial block split on OAM-x-y-z tile coordinates ({block_size}x{block_size} tile blocks, seed {seed}): "
            f"whole blocks go to train, validation ({val_ratio:.0%}) or test ({test_ratio:.0%}) so neighbouring "
            "chips never straddle splits. Label polygons are clipped to each chip and kept when at least "
            f"{MIN_BOX_VISIBILITY:.0%} of their area is visible. Train chips without any label are set aside as likely "
            "missed labels."
        ),
        **{f"{s}_chip_names": splits[s] for s in SPLITS},
    }
    log_metadata(metadata={"fair/split": {k: v for k, v in info.items() if not k.endswith("_chip_names")}})
    return info


@step(output_materializers={"trained_model_artifact": CheckpointBytesMaterializer})
def train_model(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    base_model_weights: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    num_classes: int = 1,
    model_name: str | None = None,
    base_model_id: str | None = None,
    dataset_id: str | None = None,
) -> Annotated[bytes, "trained_model_artifact"]:
    """Finetune YOLO26 on the train split (val split drives early stopping); returns `best.pt` bytes."""
    from ultralytics import YOLO
    from ultralytics import settings as yolo_settings

    if num_classes != len(CLASS_NAMES):
        raise ValueError(f"yolo-rooftop-tank-detection is a single-class detector, got num_classes={num_classes}")

    yolo_dir = _resolve_yolo_dir(dataset_chips, dataset_labels, split_info)
    yolo_settings.update({"mlflow": False})
    run_dir = Path(tempfile.mkdtemp(prefix="yolo_rooftop_tanks_run_"))

    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        model = YOLO(str(_download_checkpoint(base_model_weights)), task="detect")
        model.train(
            data=str(yolo_dir / "data.yaml"),
            epochs=int(hyperparameters["epochs"]),
            batch=int(hyperparameters.get("batch_size", 16)),
            imgsz=int(hyperparameters.get("chip_size", MODEL_INPUT_SIZE)),
            lr0=float(hyperparameters.get("learning_rate", 0.01)),
            weight_decay=WEIGHT_DECAY,
            optimizer=hyperparameters.get("optimizer", "auto"),
            cos_lr=True,
            end2end=END2END,
            patience=PATIENCE,
            freeze=int(hyperparameters.get("freeze_layers", 0)) or None,
            device=_get_device(),
            workers=int(hyperparameters.get("workers", 4)),
            seed=int(split_info["seed"]),
            # nadir aerial imagery: orientation is arbitrary; rotating axis-aligned boxes would inflate them
            fliplr=0.5,
            flipud=0.5,
            degrees=0.0,
            # default 0.5 shrinks ~20 px tanks to ~10 px; the published weights were trained with 0.2
            scale=0.2,
            mosaic=1.0,
            close_mosaic=10,
            project=str(run_dir),
            name="train",
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        trainer = model.trainer
        log_metadata(
            metadata={"val_map50": float(trainer.metrics["metrics/mAP50(B)"]), "epoch": int(trainer.epoch) + 1}
        )
        _log_yolo_loss_history(Path(trainer.save_dir))

    try:
        return Path(trainer.best).read_bytes()
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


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
    """Box precision / recall / mAP on the held-out test split (val when no test split was requested)."""
    yolo_dir = _resolve_yolo_dir(dataset_chips, dataset_labels, split_info)

    def score(checkpoint: Any) -> dict[str, Any]:
        results = _restore_checkpoint(checkpoint).val(
            data=str(yolo_dir / "data.yaml"),
            split="test",
            end2end=END2END,
            imgsz=int(hyperparameters.get("chip_size", MODEL_INPUT_SIZE)),
            batch=int(hyperparameters.get("batch_size", 16)),
            device=_get_device(),
            project=tempfile.mkdtemp(prefix="yolo_rooftop_tanks_val_"),
            plots=False,
            verbose=False,
        )
        box = results.box
        return {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
        }

    metrics = score(trained_model)
    log_evaluation_results(metrics)
    log_baseline_metrics(score(_download_checkpoint(base_model_weights)))
    return metrics


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: Any, hyperparameters: dict[str, Any]) -> Annotated[bytes, "onnx_model"]:
    """ONNX with input `images (1, 3, S, S)` in [0, 1] and output `output0 (1, 4 + classes, anchors)`, no NMS."""
    import onnx

    model = _restore_checkpoint(trained_model)
    chip_size = int(hyperparameters.get("chip_size", MODEL_INPUT_SIZE))
    onnx_path = Path(model.export(format="onnx", imgsz=chip_size, end2end=END2END))
    try:
        proto = onnx.load(str(onnx_path))
        onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
        onnx.checker.check_model(str(onnx_path))
        return onnx_path.read_bytes()
    finally:
        onnx_path.unlink(missing_ok=True)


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
