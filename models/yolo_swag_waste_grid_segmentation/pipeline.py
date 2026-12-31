import hashlib
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.inference import predict_in_blocks
from fair.stac.inputs import IMAGE_INPUT
from fair.stac.splits import block_intervals, spatial_split, sum_counts
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import CheckpointBytesMaterializer, ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_metric_intervals

from .grid import build_grid_gdf, build_mosaic, pick_utm_crs, read_cell_array_from_mosaic
from .predict import CELL_SIZE_M, CLASS_NAMES, MODEL_INPUT_SIZE
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess


def _get_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _download_checkpoint(url: str) -> Path:
    from upath import UPath

    local_path = Path(tempfile.mkdtemp()) / UPath(url).name
    local_path.write_bytes(UPath(url).read_bytes())
    return local_path


def _log_yolo_loss_history(model: Any) -> None:
    import csv

    from fair.zenml.metrics import log_loss_history

    results_csv = Path(model.trainer.save_dir) / "results.csv"
    if not results_csv.exists():
        msg = f"YOLO training wrote no loss history at {results_csv}"
        raise FileNotFoundError(msg)

    train_losses: list[float] = []
    val_losses: list[float] = []
    with results_csv.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            stripped = {k.strip(): v.strip() for k, v in row.items()}
            if "train/loss" not in stripped or "val/loss" not in stripped:
                msg = f"{results_csv} has no train/loss and val/loss columns"
                raise ValueError(msg)
            train_losses.append(float(stripped["train/loss"]))
            val_losses.append(float(stripped["val/loss"]))

    if not train_losses:
        msg = f"{results_csv} has no epochs"
        raise ValueError(msg)

    import mlflow

    for epoch, (tl, vl) in enumerate(zip(train_losses, val_losses, strict=True)):
        mlflow.log_metric("train_loss", tl, step=epoch)  # ty: ignore[possibly-missing-attribute]
        mlflow.log_metric("val_loss", vl, step=epoch)  # ty: ignore[possibly-missing-attribute]
    log_loss_history(train_losses, val_losses)


def _restore_checkpoint(trained_model: Any) -> Any:
    from ultralytics import YOLO

    if isinstance(trained_model, YOLO):
        return trained_model
    if isinstance(trained_model, bytes):
        checkpoint = Path(tempfile.mkdtemp()) / "best.pt"
        checkpoint.write_bytes(trained_model)
        return YOLO(str(checkpoint))
    return YOLO(trained_model)


def dataset_cache_dir(
    chips_path: str, labels_path: str, threshold: float, cell_size_m: float, chip_splits: dict[str, str]
) -> Path:
    splits = sorted(chip_splits.items())
    key = hashlib.sha256(
        f"{chips_path}|{labels_path}|{threshold}|{cell_size_m}|{splits}|cells named by chip".encode()
    ).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"yolo_cls_dataset_{key}"


def load_labels(labels_path: Path, target_crs) -> Any:
    import geopandas as gpd

    labels = gpd.read_file(labels_path)
    if labels.crs is None:
        labels = labels.set_crs("EPSG:4326")
    labels = labels.to_crs(target_crs)

    if "label" not in labels.columns:
        raise ValueError(f"labels in {labels_path} have no `label` column; fine-tune through FairClient to set it")
    return labels.reset_index(drop=True)


def align_bounds_to_labels(bounds_proj, label_bounds, cell_size: float) -> tuple[float, float, float, float]:
    """Move the grid origin onto the labels' cell phase so cell-sized label squares fill whole cells."""
    import math

    minx, miny, maxx, maxy = bounds_proj
    label_minx, label_miny = label_bounds[0], label_bounds[1]
    minx = label_minx + math.floor((minx - label_minx) / cell_size) * cell_size
    miny = label_miny + math.floor((miny - label_miny) / cell_size) * cell_size
    return minx, miny, maxx, maxy


def classify_cells(
    grid_gdf,
    labels_union,
    threshold: float,
    background_union=None,
    seed: int = 42,
    mosaic_ds=None,
    utm_to_mosaic=None,
    nodata=None,
) -> Any:
    grid_gdf = grid_gdf.copy()
    intersections = grid_gdf.geometry.intersection(labels_union)
    grid_gdf["overlap_fraction"] = (intersections.area / grid_gdf.geometry.area).fillna(0.0)
    grid_gdf["label"] = (grid_gdf["overlap_fraction"] >= threshold).astype(int)

    waste = grid_gdf[grid_gdf["label"] == 1]
    background = None
    if background_union is not None:
        background_intersections = grid_gdf.geometry.intersection(background_union)
        background_overlap = (background_intersections.area / grid_gdf.geometry.area).fillna(0.0)
        background = grid_gdf[(background_overlap >= threshold) & (grid_gdf["label"] == 0)]

    if background is None or background.empty:
        candidates = grid_gdf[grid_gdf["label"] == 0]
        if nodata is not None and mosaic_ds is not None and utm_to_mosaic is not None:
            candidates = candidates[
                candidates.geometry.apply(lambda geom: cell_nodata_share(mosaic_ds, geom, utm_to_mosaic, nodata) <= 0.2)
            ]
        background = candidates.sample(n=min(len(waste), len(candidates)), random_state=seed)

    if background.empty:
        msg = "No background cells available"
        raise ValueError(msg)
    return grid_gdf.loc[[*waste.index, *background.index]].copy()


def cell_nodata_share(mosaic_ds, cell_geom, utm_to_mosaic, nodata) -> float:
    arr = read_cell_array_from_mosaic(mosaic_ds, cell_geom, utm_to_mosaic, nodata)
    if arr is None or arr.size == 0:
        return 1.0
    return float(((arr == nodata).all(axis=0)).mean())


def save_arr_as_png(arr: Any, out_path: Path) -> None:
    import numpy as np
    from PIL import Image

    rgb = np.transpose(arr, (1, 2, 0)).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(out_path, format="PNG")


def resolve_chip_paths(chips_path: str) -> list[Path]:
    from fair.utils.data import resolve_directory

    return sorted(resolve_directory(chips_path).rglob("*.tif"))


def resolve_label_file(labels_path: str) -> Path:
    from fair.utils.data import resolve_directory

    labels_dir = resolve_directory(labels_path)
    if labels_dir.is_file():
        return labels_dir
    return sorted([*labels_dir.rglob("*.geojson"), *labels_dir.rglob("*.gpkg")])[0]


def reset_yolo_dirs(yolo_dir: Path) -> None:
    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)
    for split in ("train", "val", "test"):
        for cls in CLASS_NAMES:
            (yolo_dir / split / cls).mkdir(parents=True)


def projected_bounds(bounds, source_crs, target_crs) -> tuple[float, float, float, float]:
    from pyproj import Transformer

    to_proj = Transformer.from_crs(source_crs, target_crs, always_xy=True)
    xs = [bounds.left, bounds.left, bounds.right, bounds.right]
    ys = [bounds.bottom, bounds.top, bounds.bottom, bounds.top]
    px, py = to_proj.transform(xs, ys)
    return min(px), min(py), max(px), max(py)


def _prepare_yolo_classification_dataset(
    chips_path: str,
    labels_path: str,
    waste_overlap_threshold: float,
    chip_splits: dict[str, str],
    cell_size_m: float = CELL_SIZE_M,
    seed: int = 42,
) -> tuple[Path, dict[str, int], dict[str, int], dict[str, int]]:
    """Cells take the split of the chip holding their centre; cells of chips in no split are left out."""
    import mercantile
    import rasterio
    from pyproj import Transformer

    from fair.stac.splits import chip_tile

    yolo_dir = dataset_cache_dir(chips_path, labels_path, waste_overlap_threshold, cell_size_m, chip_splits)
    tile_splits = {chip_tile(name): split for name, split in chip_splits.items()}
    zoom = next(iter(tile_splits)).z
    chip_paths = resolve_chip_paths(chips_path)
    label_file = resolve_label_file(labels_path)
    reset_yolo_dirs(yolo_dir)
    train_counts: dict[str, int] = {cls: 0 for cls in CLASS_NAMES}
    val_counts: dict[str, int] = {cls: 0 for cls in CLASS_NAMES}
    test_counts: dict[str, int] = {cls: 0 for cls in CLASS_NAMES}

    mosaic_path = build_mosaic(chip_paths)
    try:
        with rasterio.open(mosaic_path) as mosaic:
            mosaic_crs = mosaic.crs
            bounds = mosaic.bounds
            nodata = mosaic.nodata

            centroid_lon = (bounds.left + bounds.right) / 2
            centroid_lat = (bounds.bottom + bounds.top) / 2
            target_crs = pick_utm_crs(centroid_lon, centroid_lat) if mosaic_crs.is_geographic else mosaic_crs

            label_polygons = load_labels(label_file, target_crs)
            waste_polygons = label_polygons[label_polygons["label"] == 1]
            if waste_polygons.empty:
                msg = "At least one label=1 waste polygon is required"
                raise ValueError(msg)
            grid_bounds = align_bounds_to_labels(
                projected_bounds(bounds, mosaic_crs, target_crs), label_polygons.total_bounds, cell_size_m
            )
            grid = build_grid_gdf(grid_bounds, cell_size_m, target_crs)
            utm_to_mosaic = Transformer.from_crs(target_crs, mosaic_crs, always_xy=True)
            to_wgs84 = Transformer.from_crs(target_crs, "EPSG:4326", always_xy=True)
            waste_union = waste_polygons.geometry.union_all()
            background_polygons = label_polygons[label_polygons["label"] == 0]
            background_union = None if background_polygons.empty else background_polygons.geometry.union_all()
            grid = classify_cells(
                grid,
                waste_union,
                waste_overlap_threshold,
                background_union=background_union,
                seed=seed,
                mosaic_ds=mosaic,
                utm_to_mosaic=utm_to_mosaic,
                nodata=nodata,
            )
            for label_value, cls_name in enumerate(CLASS_NAMES):
                for _, cell in grid[grid["label"] == label_value].iterrows():
                    centre = cell.geometry.centroid
                    tile = mercantile.tile(*to_wgs84.transform(centre.x, centre.y), zoom)
                    split = tile_splits.get(tile)
                    if split is None:
                        continue
                    arr = read_cell_array_from_mosaic(mosaic, cell.geometry, utm_to_mosaic, nodata)
                    if arr is None or arr.size == 0:
                        continue
                    out_path = (
                        yolo_dir / split / cls_name / f"cell_{int(cell.cell_id):08d}_{tile.x}-{tile.y}-{tile.z}.png"
                    )
                    save_arr_as_png(arr, out_path)
                    if split == "val":
                        val_counts[cls_name] += 1
                    elif split == "test":
                        test_counts[cls_name] += 1
                    else:
                        train_counts[cls_name] += 1
    finally:
        shutil.rmtree(mosaic_path.parent)

    return yolo_dir, train_counts, val_counts, test_counts


def _resolve_yolo_dir_for_step(
    dataset_chips: str,
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
) -> Path:
    """Resolve the generated dataset, rebuilding it in an isolated step container."""
    yolo_dir = Path(split_info["_yolo_dir"])
    if all((yolo_dir / split / cls).is_dir() for split in ("train", "val", "test") for cls in CLASS_NAMES):
        return yolo_dir

    yolo_dir, _, _, _ = _prepare_yolo_classification_dataset(
        dataset_chips,
        dataset_labels,
        waste_overlap_threshold=split_info.get("waste_overlap_threshold", 0.8),
        chip_splits=_chip_splits(split_info),
        cell_size_m=split_info.get("cell_size_m", CELL_SIZE_M),
        seed=hyperparameters.get("split_seed", 42),
    )
    return yolo_dir


def _chip_splits(split_info: dict[str, Any]) -> dict[str, str]:
    return {name: split for split in ("train", "val", "test") for name in split_info[f"{split}_chip_names"]}


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    val_ratio = hyperparameters.get("val_ratio", 0.1)
    test_ratio = hyperparameters.get("test_ratio", 0.1)
    seed = hyperparameters.get("split_seed", 42)
    waste_overlap_threshold = hyperparameters.get("waste_overlap_threshold", 0.8)
    cell_size_m = hyperparameters.get("cell_size_m", CELL_SIZE_M)

    chips_path = dataset_chips[IMAGE_INPUT]
    # spatial_split reads GeoJSON in EPSG:4326; this model also takes GeoPackage and other CRSs.
    split_labels = Path(tempfile.mkdtemp()) / "labels.geojson"
    load_labels(resolve_label_file(dataset_labels), "EPSG:4326").to_file(split_labels, driver="GeoJSON")
    chips = spatial_split(
        [path.name for path in resolve_chip_paths(chips_path)],
        val_ratio,
        test_ratio,
        seed,
        labels=str(split_labels),
    )
    yolo_dir, train_counts, val_counts, test_counts = _prepare_yolo_classification_dataset(
        chips_path,
        dataset_labels,
        waste_overlap_threshold=waste_overlap_threshold,
        chip_splits=_chip_splits(chips),
        cell_size_m=cell_size_m,
        seed=seed,
    )

    cell_counts = {"train": train_counts, "val": val_counts, "test": test_counts}
    if empty := [split for split, counts in cell_counts.items() if not any(counts.values())]:
        msg = (
            f"No cells in the {', '.join(empty)} split at cell_size_m={cell_size_m:g} and "
            f"waste_overlap_threshold={waste_overlap_threshold:.0%}. Label whole waste areas, or lower either value."
        )
        raise ValueError(msg)

    split_info = {
        **chips,
        "train_count": sum(train_counts.values()),
        "val_count": sum(val_counts.values()),
        "test_count": sum(test_counts.values()),
        "train_counts_per_class": train_counts,
        "val_counts_per_class": val_counts,
        "test_counts_per_class": test_counts,
        "waste_overlap_threshold": waste_overlap_threshold,
        "cell_size_m": cell_size_m,
        "class_names": list(CLASS_NAMES),
        "description": (
            f"{chips['description']} Each chip is cut into {cell_size_m:g} m x {cell_size_m:g} m cells that take "
            "its split; cells with >= "
            f"{waste_overlap_threshold:.0%} label coverage are 'waste', else 'background'. The split counts are cells; "
            "left_out_count is chips."
        ),
        "_yolo_dir": str(yolo_dir),
    }
    log_metadata(
        metadata={
            "fair/split": {
                k: v for k, v in split_info.items() if not k.startswith("_") and not k.endswith("_chip_names")
            }
        }
    )
    return split_info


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
) -> Annotated[Any, "trained_model_artifact"]:
    from ultralytics import YOLO
    from ultralytics import settings as yolo_settings

    epochs = hyperparameters["epochs"]
    batch_size = hyperparameters.get("batch_size", 4)
    chip_size = hyperparameters.get("chip_size", MODEL_INPUT_SIZE)
    learning_rate = hyperparameters.get("learning_rate", 0.001)
    weight_decay = hyperparameters.get("weight_decay", 0.0001)
    optimizer = hyperparameters.get("optimizer", "AdamW")
    use_cos_scheduler = hyperparameters.get("scheduler", "cosine")
    freeze_layers = hyperparameters.get("freeze_layers", 10)

    if use_cos_scheduler not in {"cosine", "none"}:
        msg = "use_cos_scheduler must be 'cosine' or 'none'"
        raise ValueError(msg)

    yolo_dir = _resolve_yolo_dir_for_step(
        dataset_chips[IMAGE_INPUT],
        dataset_labels,
        hyperparameters,
        split_info,
    )

    yolo_settings.update({"mlflow": False})
    local_weights = _download_checkpoint(base_model_weights)
    device = _get_device()

    with mlflow_training_context(
        hyperparameters,
        model_name,
        base_model_id,
        dataset_id,
    ):
        model = YOLO(str(local_weights), task="classify")
        results = model.train(
            data=str(yolo_dir),
            epochs=epochs,
            batch=batch_size,
            imgsz=chip_size,
            device=device,
            lr0=learning_rate,
            weight_decay=weight_decay,
            optimizer=optimizer,
            freeze=freeze_layers,
            cos_lr=use_cos_scheduler == "cosine",
            verbose=False,
        )
        if results and hasattr(results, "results_dict"):
            top1 = results.results_dict.get("metrics/accuracy_top1", 0.0)
            log_metadata(metadata={"accuracy_top1": float(top1), "epoch": epochs})

        _log_yolo_loss_history(model)

    saved_path = Path(tempfile.mkdtemp()) / "best.pt"
    model.save(str(saved_path))
    return saved_path.read_bytes()


def waste_scores(confusion: Any) -> dict[str, float]:
    """Waste-class precision, recall and F1 from a confusion matrix indexed [predicted, true]."""
    waste = CLASS_NAMES.index("waste")
    true_positives = float(confusion[waste, waste])
    predicted = float(confusion[waste, :].sum())
    actual = float(confusion[:, waste].sum())
    if not actual:
        raise ValueError("the test split has no waste cells, so waste recall cannot be measured")
    precision = true_positives / predicted if predicted else 0.0
    recall = true_positives / actual
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"waste_precision": precision, "waste_recall": recall, "waste_f1": f1}


def cell_chip(path: Path) -> str:
    """The x-y-z tile of the chip whose split a cell took, from the cell's file name."""
    return path.stem.rsplit("_", 1)[1]


def chip_counts(model: Any, test_dir: Path, chip_size: int) -> dict[str, dict[str, float]]:
    """Top-1 counts of the test cells per chip, which `count_scores` turns into metrics."""
    waste = CLASS_NAMES.index("waste")
    counts: dict[str, dict[str, float]] = {}
    cells = [str(path) for path in sorted(test_dir.rglob("cell_*.png"))]
    for result in model.predict(cells, imgsz=chip_size, verbose=False, stream=True):
        path = Path(result.path)
        actual = CLASS_NAMES.index(path.parent.name)
        predicted = int(result.probs.top1)
        chip = counts.setdefault(
            cell_chip(path), dict.fromkeys(("correct", "total", "waste_tp", "predicted_waste", "actual_waste"), 0.0)
        )
        chip["correct"] += predicted == actual
        chip["total"] += 1
        chip["waste_tp"] += predicted == actual == waste
        chip["predicted_waste"] += predicted == waste
        chip["actual_waste"] += actual == waste
    return counts


def count_scores(summed: dict[str, float]) -> dict[str, float]:
    """Accuracy and waste scores from summed chip counts, as `evaluate_model` reports them."""
    import numpy as np

    waste = CLASS_NAMES.index("waste")
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)))
    confusion[waste, waste] = summed["waste_tp"]
    confusion[waste, 1 - waste] = summed["predicted_waste"] - summed["waste_tp"]
    confusion[1 - waste, waste] = summed["actual_waste"] - summed["waste_tp"]
    return {"accuracy": summed["correct"] / summed["total"], **waste_scores(confusion)}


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
    chip_size = hyperparameters.get("chip_size", MODEL_INPUT_SIZE)

    yolo_dir = _resolve_yolo_dir_for_step(
        dataset_chips[IMAGE_INPUT],
        dataset_labels,
        hyperparameters,
        split_info,
    )

    def score(checkpoint: Any) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
        counts = chip_counts(_restore_checkpoint(checkpoint), yolo_dir / "test", chip_size)
        return count_scores(sum_counts(counts)), counts

    metrics_dict, counts = score(trained_model)
    log_evaluation_results(metrics_dict)
    baseline, baseline_counts = score(str(_download_checkpoint(base_model_weights)))
    log_baseline_metrics(baseline)
    log_metric_intervals(block_intervals(counts, count_scores, split_info["block_size"], baseline_counts))
    return metrics_dict


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(trained_model: Any) -> Annotated[bytes, "onnx_model"]:
    import onnx

    model = _restore_checkpoint(trained_model)
    onnx_path = model.export(format="onnx")
    proto = onnx.load(onnx_path)
    onnx.save_model(proto, onnx_path, save_as_external_data=False)
    onnx.checker.check_model(onnx_path)
    try:
        return Path(onnx_path).read_bytes()
    finally:
        Path(onnx_path).unlink(missing_ok=True)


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
    export_onnx(trained_model=trained_model)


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
