"""ZenML pipeline for UNet EfficientNet-B4 instance segmentation of buildings.

Entrypoints referenced by models/unet_effb4_buildings/stac-item.json.
Pretrained weights: nilsho01/unet-buildings-autorun-v2 (Hugging Face).

Architecture: smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None,
              in_channels=3, classes=4); predict.py documents the output channels and
              the watershed decoding.

Fine-tuning: encoder frozen, decoder only; BCE+Dice on mask channel; spatial
block split (block_size=4 on OAM tile coords).
"""

import re
import tempfile
from pathlib import Path
from typing import Annotated, Any

from zenml import log_metadata, pipeline, step

from fair.stac.inputs import IMAGE_INPUT
from fair.zenml.instrumentation import log_evaluation_results, mlflow_training_context
from fair.zenml.materializers import ONNXMaterializer
from fair.zenml.metrics import log_baseline_metrics

from .predict import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MIN_INSTANCE_PX,
    DEFAULT_SEED_H,
    MASK_CHANNEL,
    MODEL_INPUT_SIZE,
    _decode,
    _mosaic,
    _sliding_probabilities,
)
from .predict import postprocess as postprocess
from .predict import predict as predict
from .predict import preprocess as preprocess

HF_REPO = "nilsho01/unet-buildings-autorun-v2"
HF_REVISION = "ec78f888714a093c177e09c23476e083acd1d035"
NUM_OUTPUT_CHANNELS = 4


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


_TILE_NAME = re.compile(r"(\d+)-(\d+)-(\d+)\.tif$")


def _chip_names(chips_path: str) -> list[str]:
    from fair.utils.data import resolve_directory

    return sorted(p.name for p in resolve_directory(chips_path, "OAM-*").rglob("OAM-*.tif"))


def _tile_blocks(chip_names: list[str], block_size: int) -> dict[Any, list[str]]:
    blocks: dict[Any, list[str]] = {}
    for name in sorted(chip_names):
        match = _TILE_NAME.search(name)
        key = (int(match[1]) // block_size, int(match[2]) // block_size) if match else name
        blocks.setdefault(key, []).append(name)
    return blocks


def _spatial_block_split(
    chip_names: list[str], val_ratio: float, seed: int, block_size: int
) -> tuple[list[str], list[str], int]:
    """Assign whole (x // block_size, y // block_size) tile blocks to val until it holds about val_ratio of chips.

    Blocks are taken in seeded random order and skipped when they would overshoot the target by more
    than half. Chips whose names don't end in a tile x-y-z form one block each (a random chip split).
    When all chips fall in one block, the block size is halved until they span at least two, down to
    single chips. Returns the train names, the val names and the block size used.
    """
    import random

    blocks = _tile_blocks(chip_names, block_size)
    while len(blocks) < 2 and block_size > 1:
        block_size //= 2
        blocks = _tile_blocks(chip_names, block_size)
    if len(blocks) < 2:
        raise ValueError(f"need at least two chips to split into train and val, got {len(chip_names)}")

    keys = sorted(blocks, key=str)
    random.Random(seed).shuffle(keys)
    target = max(1, round(len(chip_names) * val_ratio))
    val: list[str] = []
    for key in keys:
        if len(val) >= target:
            break
        if len(val) + len(blocks[key]) <= target * 1.5:
            val.extend(blocks[key])
    if not val or len(val) == len(chip_names):
        val = list(blocks[min(blocks, key=lambda k: len(blocks[k]))])
    val_set = set(val)
    return [n for n in sorted(chip_names) if n not in val_set], sorted(val), block_size


def _chips_subset_dir(chips_path: str, names: list[str]) -> str:
    """Directory of symlinks to the named chips (and their .aux.xml sidecars) of `chips_path`."""
    from fair.utils.data import resolve_directory

    source = resolve_directory(chips_path, "OAM-*")
    by_name = {p.name: p for p in source.rglob("OAM-*.tif")}
    if missing := sorted(set(names) - by_name.keys()):
        raise FileNotFoundError(f"{len(missing)} split chips not in {chips_path}, e.g. {missing[:3]}")
    subset = Path(tempfile.mkdtemp(prefix="unet_effb4_chips_"))
    for name in names:
        chip = by_name[name]
        (subset / name).symlink_to(chip)
        sidecar = chip.with_name(name + ".aux.xml")
        if sidecar.exists():
            (subset / sidecar.name).symlink_to(sidecar)
    return str(subset)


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


def _load_hf_weights(device: str) -> tuple[Any, float]:
    """Download best.pth and best_threshold.json from HF; return (state_dict, threshold)."""
    import json

    from huggingface_hub import hf_hub_download

    ckpt_path = hf_hub_download(repo_id=HF_REPO, filename="best.pth", revision=HF_REVISION)
    thresh_path = hf_hub_download(repo_id=HF_REPO, filename="best_threshold.json", revision=HF_REVISION)

    import torch

    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    state_dict = state.get("model", state)

    threshold = 0.5
    with open(thresh_path) as fh:
        threshold = float(json.load(fh).get("threshold", 0.5))

    return state_dict, threshold


def _build_model(num_output_channels: int = NUM_OUTPUT_CHANNELS) -> Any:
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=3,
        classes=num_output_channels,
    )


def _load_base_model(base_model_weights: str, device: str) -> Any:
    """The network with `base_model_weights` loaded (an hf:// reference or a checkpoint URL or path); randomly
    initialised when it is empty."""
    import torch

    model = _build_model()
    if base_model_weights and base_model_weights.startswith("hf://"):
        state_dict, _ = _load_hf_weights(device)
        model.load_state_dict(state_dict, strict=False)
    elif base_model_weights:
        local_path = _download_checkpoint(base_model_weights)
        state = torch.load(local_path, map_location=device, weights_only=True)
        state_dict = state.get("model", state)
        model.load_state_dict(state_dict, strict=False)
    return model.to(device)


class _TorchSession:
    """The two ONNX session methods `predict` calls, over a torch model, so evaluation decodes as serving does."""

    class _Input:
        name = "input"

    def __init__(self, model: Any, device: str) -> None:
        self.model = model.to(device).eval()
        self.device = device

    def get_inputs(self) -> list[Any]:
        return [self._Input()]

    def run(self, _outputs: Any, feed: dict[str, Any]) -> list[Any]:
        import torch

        with torch.no_grad():
            x = torch.from_numpy(next(iter(feed.values()))).to(self.device)
            return [self.model(x).cpu().numpy()]


def _label_polygons(labels_path: str) -> list[Any]:
    """The polygons of the labels GeoJSON (a file, or a folder of them), in EPSG:4326."""
    import json

    from shapely.geometry import shape

    from fair.utils.data import resolve_directory

    source = resolve_directory(labels_path, "*.geojson")
    files = [source] if source.is_file() else sorted(source.glob("*.geojson"))
    if not files:
        raise FileNotFoundError(f"no GeoJSON labels in {labels_path}")
    polygons = []
    for path in files:
        for feature in json.loads(path.read_text())["features"]:
            geometry = shape(feature["geometry"]) if feature.get("geometry") else None
            if geometry is not None and geometry.geom_type in ("Polygon", "MultiPolygon") and not geometry.is_empty:
                polygons.append(geometry)
    return polygons


def _true_instances(tree: Any, polygons: list[Any], transform: Any, crs: Any, shape: tuple[int, int]) -> Any:
    """The label polygons that reach into a chip, painted as instance ids 1..N on its pixel grid (a later polygon
    over an earlier one)."""
    import numpy as np
    from rasterio.features import rasterize
    from rasterio.transform import array_bounds
    from rasterio.warp import transform_bounds, transform_geom
    from shapely.geometry import box, mapping

    bounds = transform_bounds(crs, "EPSG:4326", *array_bounds(*shape, transform))
    shapes = []
    for i, index in enumerate(sorted(tree.query(box(*bounds))), 1):
        geometry = mapping(polygons[index])
        if str(crs) != "EPSG:4326":
            geometry = transform_geom("EPSG:4326", crs, geometry)
        shapes.append((geometry, i))
    if not shapes:
        return np.zeros(shape, np.int32)
    return rasterize(shapes, out_shape=shape, transform=transform, fill=0, dtype="int32")


def _instance_scores(chips: list[tuple[Any, Any]]) -> dict[str, float]:
    """Pixel IoU and instance precision, recall, F1 and panoptic quality, pooled over (predicted, true) instance id
    maps. A predicted and a true instance match at IoU > 0.5, which makes the match unique."""
    import numpy as np

    inter = union = tp = n_pred = n_true = 0
    iou_sum = 0.0
    for pred, truth in chips:
        inter += int(((pred > 0) & (truth > 0)).sum())
        union += int(((pred > 0) | (truth > 0)).sum())
        p, t = int(pred.max()), int(truth.max())
        counts = np.bincount(pred.ravel().astype(np.int64) * (t + 1) + truth.ravel(), minlength=(p + 1) * (t + 1))
        counts = counts.reshape(p + 1, t + 1)
        both = counts[1:, 1:].astype(np.float64)
        area_pred, area_true = counts[1:].sum(1)[:, None], counts[:, 1:].sum(0)[None]
        iou = both / np.maximum(area_pred + area_true - both, 1)
        tp += int((iou > 0.5).sum())
        iou_sum += float(iou[iou > 0.5].sum())
        n_pred += int((area_pred > 0).sum())
        n_true += int((area_true > 0).sum())
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_true if n_true else 0.0
    return {
        "pixel_iou": inter / union if union else 0.0,
        "instance_precision": precision,
        "instance_recall": recall,
        "instance_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "panoptic_quality": iou_sum / (tp + 0.5 * (n_pred - tp) + 0.5 * (n_true - tp)) if n_pred + n_true else 0.0,
    }


def _evaluate(session: Any, chip_paths: list[Path], polygons: list[Any]) -> dict[str, float]:
    """`_instance_scores` of each chip decoded as `predict` decodes it with the default inference parameters."""
    from shapely import STRtree

    tree = STRtree(polygons)
    chips = []
    for path in chip_paths:
        image, _, transform, crs = _mosaic([path])
        mask_prob, centreness_prob = _sliding_probabilities(session, image, tta=False)
        pred = _decode(
            mask_prob, centreness_prob, DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_SEED_H, DEFAULT_MIN_INSTANCE_PX
        )
        chips.append((pred, _true_instances(tree, polygons, transform, crs, pred.shape)))
    return _instance_scores(chips)


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------


def _build_dataset(
    chips_path: str,
    chip_names: list[str],
    labels_path: str,
    chip_size: int,
    length: int,
    batch_size: int = 8,
    split: str = "train",
    seed: int = 42,
) -> Any:
    """Intersect the split's OAM chips with the GeoJSON labels via torchgeo.

    Only `chip_names` enter the raster index, so train windows never read val chips and vice versa.
    """
    from pyproj import CRS
    from torch.utils.data import DataLoader
    from torchgeo.datasets import RasterDataset, VectorDataset, stack_samples
    from torchgeo.samplers import GridGeoSampler, RandomGeoSampler, Units

    from fair.utils.data import resolve_directory

    local_chips = _chips_subset_dir(chips_path, chip_names)
    local_labels_dir = str(resolve_directory(labels_path, "*.geojson"))

    class _OAMDataset(RasterDataset):
        filename_glob = "OAM-*.tif"
        filename_regex = r"^OAM-(?P<x>\d+)-(?P<y>\d+)-(?P<z>\d+)\.tif$"
        is_image = True
        separate_files = False

    oam = _OAMDataset(paths=local_chips)
    labels = VectorDataset(paths=local_labels_dir, crs=CRS.from_epsg(4326), res=oam.res)
    dataset = oam & labels

    if split == "val":
        sampler = GridGeoSampler(dataset, size=chip_size, stride=chip_size, units=Units.PIXELS)
        return DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=stack_samples)

    import torch

    generator = torch.Generator().manual_seed(seed)
    sampler = RandomGeoSampler(dataset, size=chip_size, length=length, units=Units.PIXELS, generator=generator)
    return DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=stack_samples)


def _get_optimizers() -> dict[str, Any]:
    import torch

    return {
        "Adam": torch.optim.Adam,
        "AdamW": torch.optim.AdamW,
        "SGD": torch.optim.SGD,
    }


def _bce_dice_loss(pred_logit: Any, target: Any) -> Any:
    """Combined BCE + soft-Dice loss on the mask channel (binary, float target)."""
    import torch
    import torch.nn.functional as F

    target_f = target.float()
    bce = F.binary_cross_entropy_with_logits(pred_logit, target_f)

    prob = torch.sigmoid(pred_logit)
    smooth = 1.0
    intersection = (prob * target_f).sum(dim=(-2, -1))
    dice = 1.0 - (2.0 * intersection + smooth) / (prob.sum(dim=(-2, -1)) + target_f.sum(dim=(-2, -1)) + smooth)
    return bce + dice.mean()


def _train_step(
    model: Any,
    batch: dict[str, Any],
    optimizer: Any,
    device: str,
    max_grad_norm: float,
) -> float:
    import torch

    images, masks = preprocess(batch)
    images, masks = images.to(device), masks.to(device)
    output = model(images)  # (B, 4, H, W)
    mask_logit = output[:, MASK_CHANNEL, :, :]  # supervise mask channel only
    loss = _bce_dice_loss(mask_logit, masks)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
    optimizer.step()
    return loss.item()


# ---------------------------------------------------------------------------
# ZenML steps
# ---------------------------------------------------------------------------


@step
def split_dataset(
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
) -> Annotated[dict[str, Any], "split_info"]:
    val_ratio = hyperparameters.get("val_ratio", 0.2)
    seed = hyperparameters.get("split_seed", 42)
    block_size = hyperparameters.get("block_size", 4)
    sample_fraction = hyperparameters.get("sample_fraction", 1.0)

    chip_names = _chip_names(dataset_chips[IMAGE_INPUT])
    if sample_fraction < 1.0:
        chip_names = chip_names[:: max(1, round(1 / sample_fraction))]
    train_chip_names, val_chip_names, block_size = _spatial_block_split(chip_names, val_ratio, seed, block_size)

    split_info = {
        "strategy": "spatial_block",
        "val_ratio": val_ratio,
        "seed": seed,
        "block_size": block_size,
        "train_count": len(train_chip_names),
        "val_count": len(val_chip_names),
        "train_chip_names": train_chip_names,
        "val_chip_names": val_chip_names,
        "description": (
            f"Spatial block split: chips grouped into {block_size}x{block_size} OAM tile blocks, whole blocks "
            "assigned to train or val. RandomGeoSampler over train chips, GridGeoSampler over val chips."
        ),
    }
    log_metadata(metadata={"fair/split": split_info})
    return split_info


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
    epochs = hyperparameters["epochs"]
    batch_size = hyperparameters.get("batch_size", 8)
    learning_rate = hyperparameters.get("learning_rate", 5e-5)
    weight_decay = hyperparameters.get("weight_decay", 0.0001)
    chip_size = hyperparameters.get("chip_size", MODEL_INPUT_SIZE)
    samples_per_epoch = hyperparameters.get("samples_per_epoch", 500)
    optimizer_name = hyperparameters.get("optimizer", "AdamW")
    max_grad_norm = hyperparameters.get("max_grad_norm", 1.0)
    scheduler_name = hyperparameters.get("scheduler", "cosine")
    freeze_encoder = hyperparameters.get("freeze_encoder", True)
    seed = split_info["seed"]

    with mlflow_training_context(hyperparameters, model_name, base_model_id, dataset_id):
        import torch

        device = _get_device()
        # num_classes counts the semantic classes (background, building); the head always
        # has NUM_OUTPUT_CHANNELS channels (mask, distance, boundary, centreness).
        model = _load_base_model(base_model_weights, device)

        if freeze_encoder:
            for param in model.encoder.parameters():
                param.requires_grad = False

        train_loader = _build_dataset(
            dataset_chips[IMAGE_INPUT],
            split_info["train_chip_names"],
            dataset_labels,
            chip_size,
            length=samples_per_epoch,
            batch_size=batch_size,
            split="train",
            seed=seed,
        )
        val_loader = _build_dataset(
            dataset_chips[IMAGE_INPUT],
            split_info["val_chip_names"],
            dataset_labels,
            chip_size,
            length=samples_per_epoch,
            batch_size=batch_size,
            split="val",
            seed=seed,
        )

        optimizers = _get_optimizers()
        trainable = filter(lambda p: p.requires_grad, model.parameters())
        opt = optimizers[optimizer_name](trainable, lr=learning_rate, weight_decay=weight_decay)

        scheduler = None
        if scheduler_name == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        train_losses: list[float] = []
        val_losses: list[float] = []

        model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for batch in train_loader:
                total_loss += _train_step(model, batch, opt, device, max_grad_norm)
            if scheduler:
                scheduler.step()
            avg_train_loss = total_loss / max(len(train_loader), 1)

            model.eval()
            val_total = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    images, masks = preprocess(batch)
                    images, masks = images.to(device), masks.to(device)
                    output = model(images)
                    mask_logit = output[:, 0, :, :]
                    val_total += _bce_dice_loss(mask_logit, masks).item()
            avg_val_loss = val_total / max(len(val_loader), 1)
            model.train()

            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)

            import mlflow

            mlflow.log_metric("train_loss", avg_train_loss, step=epoch)  # ty: ignore[possibly-missing-attribute]
            mlflow.log_metric("val_loss", avg_val_loss, step=epoch)  # ty: ignore[possibly-missing-attribute]
            log_metadata(metadata={"loss": avg_train_loss, "epoch": epoch + 1})
            msg = f"epoch {epoch + 1}/{epochs}  train_loss={avg_train_loss:.4f}  val_loss={avg_val_loss:.4f}"
            print(msg, flush=True)

        from fair.zenml.metrics import log_loss_history

        log_loss_history(train_losses, val_losses)

    return model.cpu()


@step
def evaluate_model(
    trained_model: Any,
    dataset_chips: dict[str, str],
    dataset_labels: str,
    hyperparameters: dict[str, Any],
    split_info: dict[str, Any],
    base_model_weights: str,
    num_classes: int = 2,
    class_names: list[str] | None = None,
) -> Annotated[dict[str, Any], "metrics"]:
    """Pixel IoU and instance precision / recall / F1 / panoptic quality on the val chips, decoded as `predict`
    decodes them with the default inference parameters, for the fine-tuned model and, as its baseline, the base
    model."""
    from fair.utils.data import resolve_directory

    device = _get_device()
    by_name = {p.name: p for p in resolve_directory(dataset_chips[IMAGE_INPUT], "OAM-*").rglob("OAM-*.tif")}
    val_chips = [by_name[name] for name in split_info["val_chip_names"]]
    polygons = _label_polygons(dataset_labels)

    metrics = _evaluate(_TorchSession(trained_model, device), val_chips, polygons)
    log_evaluation_results(metrics)
    base = _load_base_model(base_model_weights, device)
    log_baseline_metrics(_evaluate(_TorchSession(base, device), val_chips, polygons))
    return metrics


@step
def run_inference(
    model_uri: str,
    input_images: dict[str, str],
    inference_params: dict[str, Any],
) -> Annotated[dict[str, Any], "predictions"]:
    from fair.serve.base import load_session

    session = load_session(model_uri)
    return predict(session, input_images, inference_params)


@step(output_materializers={"onnx_model": ONNXMaterializer})
def export_onnx(
    trained_model: Any,
    hyperparameters: dict[str, Any],
    num_classes: int = NUM_OUTPUT_CHANNELS,
) -> Annotated[bytes, "onnx_model"]:
    import os
    import tempfile

    import onnx
    import torch

    chip_size = hyperparameters.get("chip_size", MODEL_INPUT_SIZE)

    model = trained_model.cpu()
    model.eval()
    dummy = torch.randn(1, 3, chip_size, chip_size)
    fd, path = tempfile.mkstemp(suffix=".onnx")
    os.close(fd)
    try:
        torch.onnx.export(
            model,
            (dummy,),
            path,
            input_names=["input"],
            output_names=["output"],
            # Name every dynamic axis. Naming only axis 0 makes ONNX reuse
            # "batch" for height as well, so the exported signature reads
            # ["batch", 3, "batch", "Convoutput_dim_3"] and a serving layer
            # cannot tell the spatial dimensions apart.
            dynamic_axes={
                "input": {0: "batch", 2: "height", 3: "width"},
                "output": {0: "batch", 2: "height", 3: "width"},
            },
            opset_version=18,
        )
        proto = onnx.load(path)
        onnx.save_model(proto, path, save_as_external_data=False)
        onnx.checker.check_model(path)
        return Path(path).read_bytes()
    finally:
        Path(path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# ZenML pipelines
# ---------------------------------------------------------------------------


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
    export_onnx(
        trained_model=trained_model,
        hyperparameters=hyperparameters,
        num_classes=num_classes,
    )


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
