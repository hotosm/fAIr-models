"""ffdamage-xbd: footprint-free, post-event building damage points (DINOv3 ConvNeXt-L + LoRA + CenterNet head), with
the model logic in the pinned `ffdamage` package; heavy imports stay inside functions so the onnxruntime-only
inference image can import `predict`."""

import os
import tempfile
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.stac.inputs import IMAGE_INPUT
from fair.utils.data import resolve_directory, resolve_path
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import ONNXMaterializer
from fair.zenml.metrics import log_loss_history

MODEL_NAME = "ffdamage-xbd"
CHIP_SUFFIXES = {".tif", ".tiff"}
FRAME_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
# Raw (non-georeferenced) images, e.g. drone frames: the image directory holds `images.json` =
# {file name: {"gsd_m": native m/px, optional "split": "train" | "val", optional "corners": [[lon, lat] x 4] of pixel
# corners (0,0), (W,0), (W,H), (0,H)}}; labels are polygons in native pixel coordinates with property "image".
FRAMES_FILE = "images.json"
CLASS_UNDAMAGED, CLASS_DAMAGED = 1, 2
CLASS_LABELS = {CLASS_UNDAMAGED: "undamaged", CLASS_DAMAGED: "damaged"}
LABEL_PROPERTY = "label"  # class value fAIr writes on every training label (fair.stac.label_classes)
DAMAGED_PROPERTY = "damaged"  # what ffdamage reads: true / false / null
POINT_LABEL_M = 10.0  # side of the square a point label trains as
DEFAULT_GSD_M = 0.5
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_INFERENCE_PARAMS: dict[str, Any] = {
    "confidence_threshold": 0.306,
    "damage_threshold": 0.5,
    "window": 1024,
    "overlap": 128,
}


def _meta(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "gsd_m": float(params.get("gsd_m", DEFAULT_GSD_M)),
        "mean": list(DEFAULT_MEAN),
        "stride": 8,
        "source_run": MODEL_NAME,
    }


def predict(session: Any, input_images: dict[str, str], params: dict[str, Any]) -> dict[str, Any]:
    """Module-level predict for `fair.serve.base`: ffdamage predict_geotiffs / predict_frames in the fAIr schema."""
    from ffdamage.serve import predict_geotiffs

    p = {**DEFAULT_INFERENCE_PARAMS, **(params or {})}
    chips_dir, frames = _resolve_inputs(input_images[IMAGE_INPUT])
    chips = _chip_paths(chips_dir, frames)
    if not chips:
        raise FileNotFoundError(f"no input images found at {input_images[IMAGE_INPUT]}")
    if "gsd_m" not in p:
        p["gsd_m"] = _session_gsd(session)
    meta = {**_meta(p), "score_threshold": float(p["confidence_threshold"])}
    run_params = {
        "score_threshold": float(p["confidence_threshold"]),
        "damage_threshold": float(p["damage_threshold"]),
        "window": int(p["window"]),
        "overlap": int(p["overlap"]),
    }
    if frames is not None:
        from ffdamage.serve import predict_frames

        if float(p.get("input_gsd_m") or 0) > 0:
            run_params["input_gsd_m"] = float(p["input_gsd_m"])
        collection = predict_frames(session, [str(c) for c in chips], meta, run_params, frames)
    else:
        collection = predict_geotiffs(session, [str(c) for c in chips], meta, run_params)
    for feature in collection["features"]:
        props = feature["properties"]
        value = CLASS_DAMAGED if props["damaged"] else CLASS_UNDAMAGED
        feature["properties"] = {
            "class": value,
            "confidence": props["score"],
            "p_damaged": props["p_damaged"],
            **{k: props[k] for k in ("image", "px", "py") if k in props},
        }
    return collection


GSD_METADATA_KEY = "ffdamage_gsd_m"


def _session_gsd(session: Any) -> float:
    """Model GSD stored in the ONNX metadata by `export_onnx` (local models fine-tuned at another `gsd_m`)."""
    try:
        return float(session.get_modelmeta().custom_metadata_map.get(GSD_METADATA_KEY, DEFAULT_GSD_M))
    except (AttributeError, TypeError, ValueError):
        return DEFAULT_GSD_M


def preprocess(image_path: Any, params: dict[str, Any] | None = None) -> Any:
    """Chip -> float32 (1, 3, H, W) in [0, 1] at the model GSD; normalisation is inside the ONNX graph."""
    import numpy as np
    from ffdamage.geo import gsd_of, read_tile, resample_to_gsd

    img, transform, crs = read_tile(image_path)
    dst = float((params or {}).get("gsd_m", DEFAULT_GSD_M))
    img, _ = resample_to_gsd(img, transform, gsd_of(transform, crs, img.shape[:2]), dst)
    return (img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def postprocess(raw_output: Any, params: dict[str, Any] | None = None) -> Any:
    """ONNX outputs `(heat, offset, damage)` of one window -> points in window pixels (px, py, score, p_damaged)."""
    import numpy as np
    from ffdamage.decode import decode_points

    p = {**DEFAULT_INFERENCE_PARAMS, **(params or {})}
    heat, offset, damage = (np.asarray(a)[0] for a in raw_output[:3])
    return decode_points(heat, offset, damage, score_threshold=float(p["confidence_threshold"]))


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


def _resolve_inputs(href: str) -> tuple[Path, dict[str, Any] | None]:
    """(local image directory, frames metadata or None). With `images.json` next to the images the inputs are raw
    frames (any of FRAME_SUFFIXES); otherwise georeferenced GeoTIFF chips."""
    import json

    try:
        meta_dir = resolve_directory(href, FRAMES_FILE)
    except FileNotFoundError:
        meta_dir = None
    if meta_dir is not None and (meta_dir / FRAMES_FILE).is_file():
        root = resolve_directory(href, "*")
        return root, json.loads((root / FRAMES_FILE).read_text())
    return resolve_directory(href, "*.tif*"), None


def _chip_paths(chips_dir: Path, frames: dict[str, Any] | None = None) -> list[Path]:
    suffixes = FRAME_SUFFIXES if frames is not None else CHIP_SUFFIXES
    return sorted(p for p in chips_dir.iterdir() if p.suffix.lower() in suffixes)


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
    """Seeded random split of the chips / images (detection convention); the chip is the unit. Raw-frame datasets
    whose `images.json` gives every image a "split" ("train" / "val") keep that split (e.g. a spatial hold-out)."""
    import random

    chips_dir, frames = _resolve_inputs(dataset_chips[IMAGE_INPUT])
    names = [p.name for p in _chip_paths(chips_dir, frames)]
    if len(names) < 2:
        raise ValueError(f"need at least 2 images to split, found {len(names)} at {dataset_chips[IMAGE_INPUT]}")
    seed = int(hyperparameters.get("split_seed", 42))
    given = {n: (frames or {}).get(n, {}).get("split") for n in names}
    if frames is not None and all(v in ("train", "val") for v in given.values()) and len(set(given.values())) == 2:
        val_names = sorted(n for n in names if given[n] == "val")
        train_names = sorted(n for n in names if given[n] == "train")
        strategy, n_val = "predefined", len(val_names)
        description = "Split given per image in images.json (dataset-defined, e.g. a spatial hold-out)."
    else:
        val_ratio = float(hyperparameters.get("val_ratio", 0.2))
        shuffled = list(names)
        random.Random(seed).shuffle(shuffled)
        n_val = min(max(1, round(val_ratio * len(names))), len(names) - 1)
        val_names, train_names = sorted(shuffled[:n_val]), sorted(shuffled[n_val:])
        strategy = "random"
        description = (
            "Seeded random split of the sorted chip file names; whole chips go to train or validation. "
            "Neighbouring chips can share buildings, so validation figures are optimistic for a new area."
        )

    info = {
        "strategy": strategy,
        "val_ratio": n_val / len(names),
        "seed": seed,
        "train_count": len(train_names),
        "val_count": len(val_names),
        "description": description,
        "train_chip_names": train_names,
        "val_chip_names": val_names,
    }
    log_metadata(
        metadata={"fair/split": {k: v for k, v in info.items() if k not in ("train_chip_names", "val_chip_names")}}
    )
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
    adds fresh LoRA adapters to the frozen encoder (thesis recipe: 16, needs a GPU); 0 trains pyramid + heads."""
    import mlflow
    from ffdamage.checkpoint import load_full
    from ffdamage.lora import enable_lora
    from ffdamage.train import train

    chips_dir, frames = _resolve_inputs(dataset_chips[IMAGE_INPUT])
    model, meta = load_full(str(_local_weights(base_model_weights)))
    # `gsd_m`: resolution the local model is fine-tuned (and later served) at, e.g. 0.10 for drone imagery
    gsd_m = float(hyperparameters.get("gsd_m", meta.get("gsd_m", DEFAULT_GSD_M)))
    meta = {**meta, "gsd_m": gsd_m}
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


@step
def evaluate_model(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Building-level metrics on the val split at the score cutoff that maximises val F1 (`score_threshold`)."""
    from ffdamage.metrics import building_metrics, choose_score_threshold
    from ffdamage.train import predict_dataset

    chips_dir, frames = _resolve_inputs(dataset_chips[IMAGE_INPUT])
    val_ds = _dataset(
        chips_dir, frames, dataset_labels, split_info["val_chip_names"], _gsd_of_model(trained_model), hyperparameters
    )
    images, gt = val_ds.gt_table()
    device = _device()
    pred = predict_dataset(trained_model.to(device).eval(), val_ds, device=device, batch_size=1)
    trained_model.cpu()

    cutoff = choose_score_threshold(pred, gt, images) if len(pred) else 0.0
    m = building_metrics(pred, gt, images, cutoff, damage_threshold=float(hyperparameters.get("damage_threshold", 0.5)))
    metrics = {
        "building_recall": round(_finite(m["recall"]), 4),
        "damaged_recall": round(_finite(m["damaged_recall"]), 4),
        "precision": round(_finite(m["precision"]), 4),
        "duplicates_per_building": round(_finite(m["duplicates_per_gt"]), 4),
        "inspections_per_damaged": round(_finite(m["inspections_per_damaged"]), 4),
        "score_threshold": round(float(cutoff), 4),
    }
    log_metadata(metadata={"fair/recommended_inference_params": {"confidence_threshold": metrics["score_threshold"]}})
    log_evaluation_results(metrics)
    return metrics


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
