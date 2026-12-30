"""ffdamage-xbd: footprint-free, post-event building damage points (DINOv3 ConvNeXt-L + LoRA + CenterNet head), with
the model logic in the pinned `ffdamage` package. Serving code lives in predict.py (no ZenML / mlflow); heavy imports
stay inside functions."""

import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.inference import predict_in_blocks
from fair.stac.inputs import IMAGE_INPUT
from fair.stac.splits import block_intervals, spatial_split
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics, log_loss_history, log_metric_intervals

from .predict import (
    CLASS_DAMAGED,
    CLASS_UNDAMAGED,
    DEFAULT_GSD_M,
    DEFAULT_INFERENCE_PARAMS,
    FRAMES_FILE,
    GSD_METADATA_KEY,
    chip_paths,
    resolve_inputs,
)
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

LABEL_PROPERTY = "label"  # class value fAIr writes on every training label (fair.stac.label_classes)
DAMAGED_PROPERTY = "damaged"  # what ffdamage reads: true / false / null
POINT_LABEL_M = 10.0  # side of the square a point label trains as
DEFAULT_DAMAGE_RECALL_TARGET = 0.8
# Below this many damaged buildings in the tuning labels, damage_threshold keeps its default: a recall target set on
# fewer buildings moves with every single label.
MIN_DAMAGED_FOR_CUTOFF = 20
# Inspections per damaged building found that a damage cutoff below the default may cost on the tuning labels.
MAX_INSPECTIONS_PER_DAMAGED = 3.0


def _device() -> str:
    if os.environ.get("FAIR_FORCE_CPU", "").lower() in {"1", "true", "yes", "on"}:
        return "cpu"
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _local_weights(href: str) -> Path:
    if "://" not in href:
        return Path(href)
    from upath import UPath

    source = UPath(href)
    local = Path(tempfile.mkdtemp()) / (source.name or "weights.pt")
    local.write_bytes(source.read_bytes())
    return local


def _resolve_labels_geojson(labels_href: str) -> Path:
    if labels_href.endswith((".geojson", ".json")):
        return resolve_path(labels_href)
    root = resolve_directory(labels_href, "*.geojson")
    files = sorted(root.rglob("*.geojson")) or sorted(root.rglob("*.json"))
    if len(files) != 1:
        raise ValueError(f"expected exactly one labels GeoJSON under {labels_href}, found {len(files)}")
    return files[0]


def _training_labels(labels_path: Path, frames: dict[str, Any] | None) -> Path:
    """fAIr labels -> the GeoJSON ffdamage reads. `damaged` from fAIr's class value in `label` (2 = damaged,
    1 = undamaged), else an existing `damaged` property, else unknown (detection only). Point labels become squares of
    POINT_LABEL_M metres: in degrees for geographic CRS, in metres for projected ones, and in pixels
    (POINT_LABEL_M / gsd_m) for raw frames."""
    import json
    import math

    data = json.loads(labels_path.read_text())
    crs_name = ((data.get("crs") or {}).get("properties") or {}).get("name", "EPSG:4326")
    geographic = True
    if frames is None and crs_name != "EPSG:4326":
        from pyproj import CRS

        geographic = CRS.from_user_input(crs_name).is_geographic

    def square(x: float, y: float, half_x: float, half_y: float) -> list[list[float]]:
        return [
            [x - half_x, y - half_y],
            [x + half_x, y - half_y],
            [x + half_x, y + half_y],
            [x - half_x, y + half_y],
            [x - half_x, y - half_y],
        ]

    def halves(props: dict[str, Any], y: float) -> tuple[float, float]:
        half = POINT_LABEL_M / 2
        if frames is not None:
            px = half / float(frames.get(str(props.get("image")), {}).get("gsd_m", 0) or float("nan"))
            if not math.isfinite(px):
                raise ValueError(f"point label on image {props.get('image')!r} without gsd_m in {FRAMES_FILE}")
            return px, px
        if not geographic:
            return half, half
        return half / (111_320.0 * math.cos(math.radians(y))), half / 110_574.0

    features = []
    for feature in data.get("features", []):
        props = dict(feature.get("properties") or {})
        if props.get(LABEL_PROPERTY) in (CLASS_UNDAMAGED, CLASS_DAMAGED):
            props[DAMAGED_PROPERTY] = props[LABEL_PROPERTY] == CLASS_DAMAGED
        geometry = feature.get("geometry") or {}
        if geometry.get("type") in ("Point", "MultiPoint"):
            points = [geometry["coordinates"]] if geometry["type"] == "Point" else geometry["coordinates"]
            hx, hy = halves(props, float(points[0][1]) if points else 0.0)
            squares = [[square(float(x), float(y), hx, hy)] for x, y, *_ in points]
            geometry = {"type": "MultiPolygon", "coordinates": squares}
        features.append({**feature, "properties": props, "geometry": geometry})
    out = Path(tempfile.mkdtemp(prefix="ffdamage-labels-")) / "labels.geojson"
    out.write_text(json.dumps({**data, "features": features}))
    return out


def _dataset(
    chips_dir: Path,
    frames: dict[str, Any] | None,
    labels_href: str,
    names: list[str],
    gsd_m: float,
    hyperparameters: dict[str, Any],
    augment: bool = False,
) -> Any:
    from ffdamage.data import ChipDataset, FrameDataset

    labels = _training_labels(_resolve_labels_geojson(labels_href), frames)
    if frames is None:
        return ChipDataset([chips_dir / n for n in names], labels, gsd_m=gsd_m, augment=augment)
    return FrameDataset(
        [chips_dir / n for n in names],
        labels,
        frames,
        gsd_m=gsd_m,
        tile=int(hyperparameters.get("chip_size", 1024)),
        overlap=int(hyperparameters.get("overlap", 128)),
        augment=augment,
        cache_dir=tempfile.mkdtemp(prefix="ffdamage-frames-"),
    )


def _gsd_of_model(model: Any) -> float:
    return float(getattr(model, "ffdamage_meta", {}).get("gsd_m", DEFAULT_GSD_M))


def _finite(value: Any) -> float:
    value = float(value)
    return value if value == value else 0.0


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    """Spatial split of the chips (`fair.stac.splits.spatial_split`). Raw frames take the split
    `images.json` gives each image ("train", "val" or "test")."""
    chips_dir, frames = resolve_inputs(dataset_chips[IMAGE_INPUT])
    names = [p.name for p in chip_paths(chips_dir, frames)]
    given = {n: (frames or {}).get(n, {}).get("split") for n in names}
    if frames is not None:
        if set(given.values()) != {"train", "val", "test"}:
            raise ValueError(
                "Raw frames are not map tiles: give every image a split of train, val or test in images.json"
            )
        info: dict[str, Any] = {
            "strategy": "predefined",
            "description": "Split given per image in images.json (dataset-defined, e.g. a spatial hold-out).",
            "seed": int(hyperparameters.get("split_seed", 42)),
        }
        for key in ("train", "val", "test"):
            info[f"{key}_chip_names"] = sorted(n for n in names if given[n] == key)
            info[f"{key}_count"] = len(info[f"{key}_chip_names"])
    else:
        info = spatial_split(
            names,
            float(hyperparameters.get("val_ratio", 0.2)),
            float(hyperparameters.get("test_ratio", 0.1)),
            int(hyperparameters.get("split_seed", 42)),
            labels=dataset_labels,
        )
    log_metadata(metadata={"fair/split": {k: v for k, v in info.items() if not k.endswith("_chip_names")}})
    return info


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
    """Fine-tune on the train split with `ffdamage.train.train`, starting from the full checkpoint. lora_rank > 0
    adds fresh LoRA adapters to the frozen encoder (thesis recipe: 16, needs a GPU); 0 trains pyramid + heads.
    epochs = 0 returns the base model unchanged (calibrate only: `tune_cutoffs` then fits the cutoffs to the labels)."""
    import mlflow
    from ffdamage.checkpoint import load_full
    from ffdamage.lora import enable_lora
    from ffdamage.train import train

    chips_dir, frames = resolve_inputs(dataset_chips[IMAGE_INPUT])
    model, meta = load_full(str(_local_weights(base_model_weights)))
    # `gsd_m`: resolution the local model is fine-tuned (and later served) at, e.g. 0.10 for drone imagery
    gsd_m = float(hyperparameters.get("gsd_m", meta.get("gsd_m", DEFAULT_GSD_M)))
    meta = {**meta, "gsd_m": gsd_m}
    if int(hyperparameters.get("epochs", 12)) == 0:
        log_metadata(metadata={"fair/finetune": {"mode": "calibrate_only", "epochs_run": 0}})
        model = model.cpu().eval()
        model.ffdamage_meta = meta
        return model
    lora_rank = int(hyperparameters.get("lora_rank", 0))
    if lora_rank > 0:
        enable_lora(model, lora_rank)
    hp = hyperparameters
    train_ds = _dataset(chips_dir, frames, dataset_labels, split_info["train_chip_names"], gsd_m, hp, augment=True)
    val_ds = _dataset(chips_dir, frames, dataset_labels, split_info["val_chip_names"], gsd_m, hp)

    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        model, hist = train(
            model,
            train_ds,
            val_ds,
            epochs=int(hyperparameters.get("epochs", 12)),
            batch_size=int(hyperparameters.get("batch_size", 4)),
            lr=float(hyperparameters.get("learning_rate", 1e-4)),
            patience=int(hyperparameters.get("patience", 4)),
            freeze_backbone=lora_rank == 0,
            device=_device(),
            workers=int(hyperparameters.get("num_workers", min(8, os.cpu_count() or 1))),
            seed=int(split_info["seed"]),
        )
        for i, loss in enumerate(hist["train_loss"]):
            mlflow.log_metric("train_loss", float(loss), step=i)  # ty: ignore[possibly-missing-attribute]
            if hist["val_loss"][i] == hist["val_loss"][i]:
                mlflow.log_metric("val_loss", float(hist["val_loss"][i]), step=i)  # ty: ignore[possibly-missing-attribute]
    val_losses = [float(v) for v in hist["val_loss"]]
    if val_losses and all(v == v for v in val_losses):
        log_loss_history([float(v) for v in hist["train_loss"]], val_losses)

    model = model.cpu().eval()
    model.ffdamage_meta = meta
    return model


def _predict_split(
    model: Any, dataset_chips: dict[str, str], dataset_labels: str, names: list[str], hyperparameters: dict[str, Any]
) -> tuple[Any, Any, Any]:
    """(predictions, ground-truth table, image table) of `model` on the chips `names`, at the model's GSD. The score is
    the one serving returns: damage-weighted when `damage_weight` > 0."""
    from ffdamage.decode import damage_weighted_score
    from ffdamage.train import predict_dataset

    chips_dir, frames = resolve_inputs(dataset_chips[IMAGE_INPUT])
    ds = _dataset(chips_dir, frames, dataset_labels, names, _gsd_of_model(model), hyperparameters)
    images, gt = ds.gt_table()
    device = _device()
    pred = predict_dataset(model.to(device).eval(), ds, device=device, batch_size=1)
    model.cpu()
    weight = float(hyperparameters.get("damage_weight", DEFAULT_INFERENCE_PARAMS["damage_weight"]))
    return pred.assign(score=damage_weighted_score(pred["score"], pred["p_damaged"], weight)), gt, images


def _building_metrics(pred: Any, gt: Any, images: Any, damage_threshold: float, cutoff: float) -> dict[str, float]:
    """fair:metrics_spec metrics at the detection cutoff `cutoff` (`score_threshold`)."""
    from ffdamage.metrics import building_metrics

    m = building_metrics(pred, gt, images, cutoff, damage_threshold=damage_threshold)
    return {
        "building_recall": round(_finite(m["recall"]), 4),
        "damaged_recall": round(_finite(m["damaged_recall"]), 4),
        "precision": round(_finite(m["precision"]), 4),
        "duplicates_per_building": round(_finite(m["duplicates_per_gt"]), 4),
        "inspections_per_damaged": round(_finite(m["inspections_per_damaged"]), 4),
        "score_threshold": round(float(cutoff), 4),
    }


def _chip_counts(
    pred: Any, gt: Any, images: Any, damage_threshold: float, cutoff: float, names: list[str]
) -> dict[str, dict[str, int]]:
    """Per test chip name, the counts `building_metrics` divides; points match only within their own image."""
    from ffdamage.metrics import DUP, PHANTOM, TP, match_points

    pred = pred[pred["score"] >= cutoff].reset_index(drop=True)
    gt = gt.reset_index(drop=True)
    m = match_points(pred, gt, images)
    damaged = m.is_gt & (gt["damaged"].to_numpy(float) == 1)
    flagged = pred["p_damaged"].to_numpy(float) >= damage_threshold
    found = damaged & (m.gt_pred >= 0)
    found[found] = flagged[m.gt_pred[found]]
    gt_ids, pred_ids = gt["image_id"].to_numpy(), pred["image_id"].to_numpy()
    chip = {Path(name).stem: name for name in names}
    keys = ("buildings", "tp", "duplicates", "phantoms", "damaged", "damaged_found", "inspections")
    counts = {chip[str(i)]: dict.fromkeys(keys, 0) for i in images["image_id"]}
    for key, ids in (
        ("buildings", gt_ids[m.is_gt]),
        ("tp", pred_ids[m.status == TP]),
        ("duplicates", pred_ids[m.status == DUP]),
        ("phantoms", pred_ids[m.status == PHANTOM]),
        ("damaged", gt_ids[damaged]),
        ("damaged_found", gt_ids[found]),
        ("inspections", pred_ids[flagged]),
    ):
        for i in ids:
            counts[chip[str(i)]][key] += 1
    return counts


def metrics_from_counts(counts: Mapping[str, float]) -> dict[str, float]:
    """`_building_metrics` (without score_threshold) from summed `_chip_counts`; ZeroDivisionError without buildings."""
    kept = counts["tp"] + counts["duplicates"] + counts["phantoms"]
    return {
        "building_recall": counts["tp"] / counts["buildings"],
        "damaged_recall": counts["damaged_found"] / counts["damaged"],
        "precision": counts["tp"] / kept if kept else 0.0,
        "duplicates_per_building": counts["duplicates"] / counts["buildings"],
        "inspections_per_damaged": counts["inspections"] / max(counts["damaged_found"], 1),
    }


def damage_cutoff(
    p_found: Any, n_damaged: int, target: float, p_alerts: Any, max_inspections: float = MAX_INSPECTIONS_PER_DAMAGED
) -> tuple[float | None, dict[str, Any]]:
    """Highest p_damaged cutoff that flags at least `target` of the `n_damaged` labelled damaged buildings, from the
    p_damaged of those the detector found (`p_found`) and of every alert with a known outcome (`p_alerts`).
    None (keep the default) with fewer than MIN_DAMAGED_FOR_CUTOFF damaged buildings, or when the detector found too few
    to reach the target: chasing it would flag nearly every building. A cutoff below the default may cost at most
    `max_inspections` inspections per damaged building found (or what the default costs, if more); past that it is
    raised to the lowest one that does not."""
    import numpy as np

    ps = np.sort(np.asarray(p_found, dtype=float))[::-1]
    alerts = np.asarray(p_alerts, dtype=float)
    default = float(DEFAULT_INFERENCE_PARAMS["damage_threshold"])

    def cost(cutoff: float) -> float:
        hits = int((ps >= cutoff).sum())
        return float((alerts >= cutoff).sum()) / hits if hits else math.inf

    need = max(1, math.ceil(target * n_damaged - 1e-9))
    reachable = len(ps) >= need
    cutoff, capped = None, False
    if n_damaged >= MIN_DAMAGED_FOR_CUTOFF and reachable and target > 0:
        cutoff = math.floor(float(ps[need - 1]) * 1e4) / 1e4  # rounded down, so the boundary building stays flagged
        if cutoff < default:
            limit = max(max_inspections, cost(default)) if math.isfinite(cost(default)) else max_inspections
            steps = [cutoff, *(math.floor(v * 1e4) / 1e4 for v in ps[::-1] if cutoff < v < default), default]
            chosen = next((c for c in steps if cost(c) <= limit), default)
            cutoff, capped = chosen, chosen > cutoff
    used = default if cutoff is None else cutoff
    recall = float((ps >= used).sum()) / n_damaged if n_damaged else 0.0
    return cutoff, {
        "n_damaged": int(n_damaged),
        "n_damaged_found": len(ps),
        "recall_ceiling": round(len(ps) / n_damaged, 4) if n_damaged else 0.0,
        "target": float(target),
        "target_reached": recall >= target - 1e-9,
        "kept_default": cutoff is None,
        "capped_by_cost": capped,
        "damaged_recall": round(recall, 4),
        "inspections_per_damaged": round(cost(used), 4) if math.isfinite(cost(used)) else 0.0,
    }


@step
def evaluate_model(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str = "",
    num_classes: int = 2,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Building-level metrics on the test split at the score cutoff that maximises val F1 (`score_threshold`) and the
    default damage threshold, for the fine-tuned model and, as its baseline, the base model."""
    from ffdamage.checkpoint import load_full
    from ffdamage.metrics import choose_score_threshold

    damage_threshold = float(hyperparameters.get("damage_threshold", DEFAULT_INFERENCE_PARAMS["damage_threshold"]))

    names = split_info["test_chip_names"]
    # Raw frames are cut into overlapping windows, not x-y-z tiles, and their predefined split has no block size.
    tiles = "block_size" in split_info

    def score(model: Any) -> tuple[dict[str, float], dict[str, dict[str, int]]]:
        val = _predict_split(model, dataset_chips, dataset_labels, split_info["val_chip_names"], hyperparameters)
        cutoff = choose_score_threshold(*val) if len(val[0]) else 0.0
        test = _predict_split(model, dataset_chips, dataset_labels, names, hyperparameters)
        counts = _chip_counts(*test, damage_threshold, cutoff, names) if tiles else {}
        return _building_metrics(*test, damage_threshold, cutoff), counts

    metrics, counts = score(trained_model)
    log_evaluation_results(metrics)
    base_counts = None
    if base_model_weights:
        base, base_meta = load_full(str(_local_weights(base_model_weights)))
        base.ffdamage_meta = base_meta
        base_metrics, base_counts = score(base)
        log_baseline_metrics(base_metrics)
    if tiles:
        intervals = block_intervals(counts, metrics_from_counts, split_info["block_size"], baseline_counts=base_counts)
        log_metric_intervals(intervals)
    return metrics


@step
def tune_cutoffs(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
) -> Annotated[dict[str, Any], "recommended_inference_params"]:
    """Cutoffs fitted to the user's labels, which promotion makes the local model's defaults: `confidence_threshold`
    = the detection cutoff with the best F1, `damage_threshold` = the highest p_damaged cutoff that flags
    `damage_recall_target` of the labelled damaged buildings, within a limit on its inspection cost (see
    `damage_cutoff`). Damaged recall and inspections per damaged building found are logged. Fitted on the val chips,
    or on all chips when epochs = 0 (calibrate only: no chip was trained on). The labels are the areas the user
    chose, not a random sample, so the cutoffs are calibrated for those areas and carry no guarantee elsewhere."""
    import numpy as np
    from ffdamage.metrics import choose_score_threshold, match_points

    names = list(split_info["val_chip_names"])
    if int(hyperparameters.get("epochs", 12)) == 0:
        names = sorted({*split_info["train_chip_names"], *names})
    pred, gt, images = _predict_split(trained_model, dataset_chips, dataset_labels, names, hyperparameters)
    target = float(hyperparameters.get("damage_recall_target", DEFAULT_DAMAGE_RECALL_TARGET))
    if len(pred) == 0:
        log_metadata(metadata={"fair/tune_cutoffs": {"chips": len(names), "kept_default": True, "points": 0}})
        return {}
    conf = math.floor(float(choose_score_threshold(pred, gt, images)) * 1e4) / 1e4
    kept = pred[pred.score >= conf].reset_index(drop=True)
    match = match_points(kept, gt, images)
    gt_pred, pred_gt = np.asarray(match.gt_pred), np.asarray(match.pred_gt)
    label = gt["damaged"].to_numpy(dtype=float)
    p_damaged = kept["p_damaged"].to_numpy()
    # an alert on a building whose damage nobody labelled says nothing about the cost
    unknown = (pred_gt >= 0) & np.isnan(label[np.maximum(pred_gt, 0)]) if len(label) else np.zeros(len(kept), bool)
    found = (label == 1) & (gt_pred >= 0)
    cutoff, info = damage_cutoff(p_damaged[gt_pred[found]], int((label == 1).sum()), target, p_damaged[~unknown])
    # the cutoff only holds for the score it was fitted on, so the weight goes with it
    weight = float(hyperparameters.get("damage_weight", DEFAULT_INFERENCE_PARAMS["damage_weight"]))
    recommended: dict[str, Any] = {"confidence_threshold": conf, "damage_weight": weight}
    if cutoff is not None:
        recommended["damage_threshold"] = cutoff
    log_metadata(metadata={"fair/tune_cutoffs": {**info, "chips": len(names), "recommended": recommended}})
    return recommended


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(
    trained_model: Any,
    hyperparameters: dict[str, Any],
) -> Annotated[bytes, "onnx_model"]:
    """ONNX with the ffdamage contract: `image` (B, 3, H, W) in [0, 1], outputs `heat`, `offset`, `damage` at stride 8.
    Quantized int8 on MatMul/Gemm like the shipped base model (CPU serving)."""
    import onnx
    from ffdamage.export import export_onnx as export
    from ffdamage.export import quantize_int8mm

    with tempfile.TemporaryDirectory() as tmpdir:
        fp32 = str(Path(tmpdir) / "model_fp32.onnx")
        path = str(Path(tmpdir) / "model.onnx")
        export(trained_model, fp32, tile=int(hyperparameters.get("chip_size", 1024)))
        quantize_int8mm(fp32, path)
        m = onnx.load(path)
        onnx.helper.set_model_props(m, {GSD_METADATA_KEY: str(_gsd_of_model(trained_model))})
        onnx.save(m, path)
        onnx.checker.check_model(path)
        return Path(path).read_bytes()


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    session = load_session(model_uri)
    if resolve_inputs(input_images[IMAGE_INPUT])[1] is not None:
        return predict(session, input_images, inference_params)
    return predict_in_blocks(predict, session, input_images, inference_params)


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
    tune_cutoffs(
        trained_model=trained_model,
        dataset_chips=dataset_chips,
        dataset_labels=dataset_labels,
        hyperparameters=hyperparameters,
        split_info=split_info,
    )
    export_onnx(trained_model=trained_model, hyperparameters=hyperparameters)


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
