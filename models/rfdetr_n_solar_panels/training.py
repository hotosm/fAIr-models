"""Training-side helpers: labels -> pixel boxes, Roboflow-COCO export, rfdetr fine-tuning, checkpoint and ONNX bytes.

Everything here needs torch, rfdetr and shapely, so `pipeline.py` imports it inside the training steps only; the
serving image never loads this module.
"""

from __future__ import annotations

import io
import json
import logging
import os
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rasterio.warp
from rasterio.transform import Affine

from .inference import WEB_MERCATOR, WGS84, read_chip
from .params import TrainParams
from .tiles import tile_transform

log = logging.getLogger(__name__)

CLASS_NAME = "solar_panel"
COCO_CATEGORY = {"id": 0, "name": CLASS_NAME, "supercategory": "none"}
MIN_BOX_PX = 3.0  # the Freetown conversion rule: label boxes thinner than this are dropped
CHECKPOINT_PREFERENCE = ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth")
SCRUBBED_ARGS = ("dataset_dir", "output_dir", "resume", "project", "run", "notes")
Box = tuple[float, float, float, float]


# --- labels -> boxes -------------------------------------------------------------------------------------------------


def load_label_polygons(labels: Path) -> list[Any]:
    """Polygon parts (shapely, EPSG:4326) of every Polygon/MultiPolygon feature of a GeoJSON file."""
    from shapely.geometry import shape

    polygons: list[Any] = []
    for feature in json.loads(labels.read_text(encoding="utf-8")).get("features", []):
        geometry = feature.get("geometry")
        if not geometry or geometry.get("type") not in {"Polygon", "MultiPolygon"}:
            continue
        geom = shape(geometry)
        if not geom.is_valid:
            geom = geom.buffer(0)
        polygons.extend(geom.geoms if geom.geom_type == "MultiPolygon" else [geom])
    return [polygon for polygon in polygons if not polygon.is_empty]


def _chip_frame(path: Path) -> tuple[int, int, Affine, str]:
    with rasterio.open(path) as src:
        width, height, transform, crs = src.width, src.height, src.transform, src.crs
    if crs is None or transform.is_identity:
        return width, height, Affine(*tile_transform(path.name, width, height)), WEB_MERCATOR
    return width, height, transform, crs.to_string()


def labels_for_chips(
    chips_dir: Path, labels: Path, names: list[str], min_box_px: float = MIN_BOX_PX
) -> dict[str, list[Box]]:
    """Per chip name, the pixel boxes `(x1, y1, x2, y2)` of the label polygons that fall inside the chip.

    Polygons are projected into the chip's CRS, cut to the chip and boxed; a box is kept when both sides are at least
    `min_box_px`, so panels cut by a tile edge stay labelled the way the base model was trained. Chips without labels
    get an empty list.
    """
    from shapely.geometry import box, shape
    from shapely.ops import transform as shapely_transform
    from shapely.strtree import STRtree

    polygons = load_label_polygons(labels)
    tree = STRtree(polygons) if polygons else None
    out: dict[str, list[Box]] = {}
    for name in names:
        width, height, transform, crs = _chip_frame(chips_dir / name)
        out[name] = []
        if tree is None:
            continue
        west, south, east, north = rasterio.warp.transform_bounds(
            crs, WGS84, *rasterio.transform.array_bounds(height, width, transform), densify_pts=21
        )
        inverse = ~transform
        for index in tree.query(box(west, south, east, north)):
            projected = rasterio.warp.transform_geom(WGS84, crs, polygons[int(index)].__geo_interface__)
            pixels = shapely_transform(lambda xs, ys, inv=inverse: _to_pixels(inv, xs, ys), shape(projected))
            inside = pixels.intersection(box(0, 0, width, height))
            if inside.is_empty:
                continue
            x1, y1, x2, y2 = inside.bounds
            if x2 - x1 >= min_box_px and y2 - y1 >= min_box_px:
                out[name].append((float(x1), float(y1), float(x2), float(y2)))
    return out


def _to_pixels(inverse: Affine, xs: Any, ys: Any) -> tuple[np.ndarray, np.ndarray]:
    cols, rows = zip(
        *(inverse * (x, y) for x, y in zip(np.atleast_1d(xs), np.atleast_1d(ys), strict=True)), strict=True
    )
    return np.asarray(cols), np.asarray(rows)


# --- Roboflow-COCO layout for rfdetr ---------------------------------------------------------------------------------


def write_coco_split(chips_dir: Path, names: list[str], boxes: dict[str, list[Box]], target: Path) -> None:
    """Chips (as PNG) and `_annotations.coco.json` of one split; chips without boxes are kept as negatives."""
    from PIL import Image

    target.mkdir(parents=True, exist_ok=True)
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for image_id, name in enumerate(names):
        rgb, _, _ = read_chip(chips_dir / name)
        file_name = f"{Path(name).stem}.png"
        Image.fromarray(rgb).save(target / file_name)
        images.append({"id": image_id, "file_name": file_name, "width": rgb.shape[1], "height": rgb.shape[0]})
        for x1, y1, x2, y2 in boxes.get(name, []):
            annotations.append(
                {
                    "id": len(annotations),
                    "image_id": image_id,
                    "category_id": COCO_CATEGORY["id"],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0,
                }
            )
    payload = {"images": images, "annotations": annotations, "categories": [COCO_CATEGORY]}
    (target / "_annotations.coco.json").write_text(json.dumps(payload), encoding="utf-8")


def write_coco_dataset(
    chips_dir: Path, boxes: dict[str, list[Box]], train_names: list[str], val_names: list[str], out_dir: Path
) -> Path:
    """Roboflow layout `train/` and `valid/` under `out_dir` (no `test/`: `run_test` is off); returns `out_dir`."""
    write_coco_split(chips_dir, train_names, boxes, out_dir / "train")
    write_coco_split(chips_dir, val_names, boxes, out_dir / "valid")
    return out_dir


# --- rfdetr model, training, checkpoints -----------------------------------------------------------------------------


def build_detector(checkpoint: Path | None, device: str) -> Any:
    """`RFDETRNano` with one class, loading `checkpoint` (rfdetr format) or random-initialised when `None`."""
    from rfdetr import RFDETRNano

    kwargs: dict[str, Any] = {"num_classes": 1, "device": device, "pretrain_weights": None}
    if checkpoint is not None:
        kwargs["pretrain_weights"] = str(checkpoint)
    if device == "cpu":
        kwargs["fused_optimizer"] = False  # the fused AdamW/EMA kernels are CUDA-only
    return RFDETRNano(**kwargs)


def train_kwargs(params: TrainParams, seed: int, device: str, dataset_dir: Path, output_dir: Path) -> dict[str, Any]:
    """`RFDETR.train(...)` keyword arguments for the fine-tune recipe, CPU-safe when `device == "cpu"`."""
    kwargs: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "epochs": params.epochs,
        "batch_size": params.batch_size,
        "grad_accum_steps": params.grad_accum_steps,
        "lr": params.learning_rate,
        "lr_encoder": params.learning_rate * params.encoder_lr_factor,
        "weight_decay": params.weight_decay,
        "use_ema": params.use_ema,
        "early_stopping": params.early_stopping_patience > 0,
        "early_stopping_patience": max(params.early_stopping_patience, 1),
        "multi_scale": "per-batch" if params.multi_scale else "off",
        "expanded_scales": params.multi_scale,
        "scale_jitter": params.multi_scale,
        "aug_config": None if params.flip_augmentation else {},  # None: rfdetr default (random h-flip); {}: none
        "class_names": [CLASS_NAME],
        "seed": seed,
        "device": device,
        "num_workers": 0 if device == "cpu" else 2,
        "checkpoint_interval": 10_000,  # only the best/last checkpoints are kept
        "tensorboard": False,
        "wandb": False,
        "mlflow": False,
        "run_test": False,
        "progress_bar": None,
    }
    if device == "cpu":
        kwargs["amp_dtype"] = None
    return kwargs


def train_rfdetr(
    checkpoint: Path, dataset_dir: Path, output_dir: Path, params: TrainParams, seed: int, device: str
) -> Path:
    """Fine-tune from `checkpoint` on the Roboflow dataset; returns rfdetr's best stripped checkpoint file."""
    detector = build_detector(checkpoint, device)
    detector.train(**train_kwargs(params, seed, device, dataset_dir, output_dir))
    for name in CHECKPOINT_PREFERENCE:
        if (output_dir / name).exists():
            return output_dir / name
    raise FileNotFoundError(f"rfdetr wrote none of {CHECKPOINT_PREFERENCE} to {output_dir}")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, bool | int | float | str) or value is None:
        return value
    return str(value)


def checkpoint_bytes(path: Path) -> bytes:
    """An rfdetr checkpoint file as `torch.save` bytes, run-specific paths removed from its `args`."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    args = dict(payload.get("args") or {})
    for key in SCRUBBED_ARGS:
        if key in args:
            args[key] = None
    payload["args"] = _json_safe(args)
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def random_init_checkpoint_bytes(seed: int = 0) -> bytes:
    """A random-initialised RF-DETR-N checkpoint in rfdetr's format (offline tests)."""
    from importlib.metadata import version

    import torch

    torch.manual_seed(seed)
    detector = build_detector(None, "cpu")
    args = _json_safe(vars(detector.model.args))
    args["class_names"] = [CLASS_NAME]
    payload = {
        "model": detector.model.model.state_dict(),
        "args": args,
        "model_name": "RFDETRNano",
        "model_config": _json_safe(detector.model_config.model_dump()),
        "rfdetr_version": version("rfdetr"),
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def write_checkpoint(data: bytes, directory: Path) -> Path:
    path = directory / "checkpoint.pth"
    path.write_bytes(data)
    return path


def export_onnx_bytes(checkpoint: bytes, work_dir: Path) -> bytes:
    """ONNX (opset 17, static batch 1, 384 px) of a checkpoint via rfdetr's exporter, checked with `onnx.checker`."""
    import onnx

    detector = build_detector(write_checkpoint(checkpoint, work_dir), "cpu")
    exported = Path(
        detector.export(
            output_dir=str(work_dir / "export"), format="onnx", opset_version=17, batch_size=1, verbose=False
        )
    )
    data = exported.read_bytes()
    onnx.checker.check_model(onnx.load_from_string(data))
    return data


def cpu_forced() -> bool:
    return os.environ.get("FAIR_FORCE_CPU", "").lower() in {"1", "true", "yes", "on"}
