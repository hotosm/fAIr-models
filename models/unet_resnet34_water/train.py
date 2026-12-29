"""Training utilities for U-Net/ResNet34 binary water segmentation.

fAIr supplies 256x256 OAM GeoTIFF chips and a GeoJSON labels asset.
Each chip is read directly; polygon labels are rasterized into a binary water mask
and the GeoTIFF dataset mask becomes the validity mask. Pixels outside valid
imagery are excluded from BCE + Dice loss and evaluation.
"""

from __future__ import annotations

import io
import random
import tempfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
from rasterio.features import rasterize
from shapely.geometry import mapping
from torch import nn
from torch.utils.data import DataLoader, Dataset

IMAGE_SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _read_labels(labels_path: str | Path) -> gpd.GeoDataFrame:
    path = Path(labels_path)
    if path.is_dir():
        files = sorted(path.rglob("*.geojson")) + sorted(path.rglob("*.json"))
        if not files:
            raise FileNotFoundError(f"No GeoJSON labels found in {path}")
        frames = []
        for item in files:
            frame = gpd.read_file(item)
            if not frame.empty:
                frames.append(frame)
        if not frames:
            raise ValueError(f"No features found in {path}")
        # All label files should be in the same CRS; convert to first file CRS.
        target_crs = frames[0].crs
        if target_crs is None:
            raise ValueError("Label GeoJSON has no CRS")
        return gpd.GeoDataFrame(
            __import__("pandas").concat([f.to_crs(target_crs) for f in frames], ignore_index=True),
            crs=target_crs,
        )
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        raise ValueError(f"{path}: label GeoJSON has no CRS")
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    try:
        gdf.geometry = gdf.geometry.make_valid()
    except AttributeError:
        gdf.geometry = gdf.geometry.buffer(0)
    return gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()


def label_polygons(labels_path: str | Path) -> gpd.GeoDataFrame:
    """Load polygon labels once for evaluation and rasterization."""
    gdf = _read_labels(labels_path)
    return gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()


def _water_geometries(gdf: gpd.GeoDataFrame, image_crs: Any):
    if gdf.empty:
        return []
    if gdf.crs is None:
        raise ValueError("Labels have no CRS")
    local = gdf.to_crs(image_crs)
    local = local[local.geometry.notna() & ~local.geometry.is_empty]
    # fAIr's label preparation maps the selected model class to label=1.
    # If a label column exists, retain positive class features only.
    if "label" in local.columns:
        local = local[local["label"].astype(str).isin(["1", "1.0", "water"])]
    local = local[local.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    return [mapping(g) for g in local.geometry if g is not None and not g.is_empty]


class OAMChipDataset(Dataset):
    def __init__(self, chip_paths: list[Path], labels: gpd.GeoDataFrame):
        self.paths = chip_paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with rasterio.open(path) as src:
            if src.count < 3:
                raise ValueError(f"{path} has fewer than 3 bands")
            if src.width != IMAGE_SIZE or src.height != IMAGE_SIZE:
                raise ValueError(f"{path} is {src.width}x{src.height}; expected {IMAGE_SIZE}x{IMAGE_SIZE}")
            image = src.read((1, 2, 3), out_dtype="uint8")
            valid = src.dataset_mask()
            geoms = _water_geometries(self.labels, src.crs)
            water = (
                rasterize(
                    [(g, 1) for g in geoms],
                    out_shape=(src.height, src.width),
                    transform=src.transform,
                    fill=0,
                    dtype="uint8",
                    all_touched=False,
                )
                if geoms
                else np.zeros((src.height, src.width), dtype=np.uint8)
            )

        valid = (valid > 0).astype(np.float32)
        water = (water > 0).astype(np.float32)
        water[valid == 0] = 0
        x = np.moveaxis(image.astype(np.float32) / 255.0, 0, -1)
        x = (x - MEAN) / STD
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        y = torch.from_numpy(water[None])
        v = torch.from_numpy(valid[None])
        return x, y, v


def build_loader(
    chips_path: str | Path,
    chip_names: list[str],
    labels_path: str | Path,
    batch_size: int = 8,
    shuffle: bool = False,
    workers: int = 0,
) -> DataLoader:
    root = Path(chips_path)
    paths_by_name = {p.name: p for p in root.rglob("*.tif")}
    paths_by_name.update({p.name: p for p in root.rglob("*.tiff")})
    missing = [name for name in chip_names if name not in paths_by_name]
    if missing:
        raise FileNotFoundError(f"{len(missing)} chip(s) not found; first: {missing[0]}")
    paths = [paths_by_name[name] for name in chip_names]
    labels = labels_path if isinstance(labels_path, gpd.GeoDataFrame) else label_polygons(labels_path)
    return DataLoader(
        OAMChipDataset(paths, labels),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def loss_fn(logits, target, valid, eps: float = 1e-6):
    bce_map = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce_map * valid).sum() / valid.sum().clamp_min(1.0)
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (probs * target * valid).sum(dims)
    denom = ((probs + target) * valid).sum(dims)
    usable = valid.sum(dims) > 0
    dice = (2 * inter + eps) / (denom + eps)
    dice_loss = 1 - dice[usable].mean() if usable.any() else logits.sum() * 0
    return bce + dice_loss


@torch.no_grad()
def evaluate(model, loader, target_device, max_batches: int = 0):
    model.eval()
    inter = pred_sum = target_sum = correct = valid_sum = loss_sum = 0.0
    n = 0
    for i, (x, y, v) in enumerate(loader, 1):
        if max_batches and i > max_batches:
            break
        x, y, v = x.to(target_device), y.to(target_device), v.to(target_device)
        logits = model(x)
        loss = loss_fn(logits, y, v)
        pred = (torch.sigmoid(logits) >= 0.5).float()
        inter += (pred * y * v).sum().item()
        pred_sum += (pred * v).sum().item()
        target_sum += (y * v).sum().item()
        correct += ((pred == y).float() * v).sum().item()
        valid_sum += v.sum().item()
        loss_sum += loss.item()
        n += 1
    eps = 1e-8
    return {
        "loss": loss_sum / max(n, 1),
        "dice": 2 * inter / (pred_sum + target_sum + eps),
        "iou": inter / (pred_sum + target_sum - inter + eps),
        "precision": inter / (pred_sum + eps),
        "recall": inter / (target_sum + eps),
        "accuracy": correct / (valid_sum + eps),
    }


def load_model(weights: str | Path | io.BytesIO, target_device=None):
    target_device = target_device or device()
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None,
    )
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    return model.to(target_device)


def checkpoint_bytes(model) -> bytes:
    buffer = io.BytesIO()
    torch.save({"model_state_dict": model.state_dict()}, buffer)
    return buffer.getvalue()


def onnx_bytes(model, chip_size: int = IMAGE_SIZE) -> bytes:
    model = model.cpu().eval()
    dummy = torch.zeros(1, 3, chip_size, chip_size, dtype=torch.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = Path(tmpdir) / "model.onnx"

        torch.onnx.export(
            model,
            (dummy,),
            str(onnx_path),
            input_names=["image"],
            output_names=["water_logits"],
            dynamic_axes={
                "image": {0: "batch"},
                "water_logits": {0: "batch"},
            },
            opset_version=18,
            dynamo=False,
        )

        import onnx

        # Load external tensor data into the ONNX model.
        exported_model = onnx.load(
            str(onnx_path),
            load_external_data=True,
        )

        # Serialize as a self-contained ONNX protobuf.
        onnx.checker.check_model(exported_model)

        return exported_model.SerializeToString()
