"""Training and evaluation for unet-effb4-buildings, everything that needs torch. pipeline.py loads this module inside
its steps, so the fAIr client can import the pipeline without torch.

Fine-tuning supervises all four output channels with the targets and loss of the base training run
(fair-models DistTransformTargets and dist_loss, run with --sep-weight 10 --sep-sigma 4 --boundary-weight 4
--boundary-sigma 5 --ib-dilate 2). Buildings are the connected components of the label mask, as there.
"""

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from pyproj import CRS
from rasterio.features import rasterize
from rasterio.transform import array_bounds
from rasterio.warp import transform_bounds, transform_geom
from scipy import ndimage
from shapely import STRtree
from shapely.geometry import box, mapping, shape
from torch.utils.data import DataLoader
from torchgeo.datasets import RasterDataset, VectorDataset, stack_samples
from torchgeo.samplers import GridGeoSampler, RandomGeoSampler, Units
from upath import UPath

from fair.stac.splits import sum_counts
from fair.utils.data import resolve_directory

from . import decode

HF_REPO = "nilsho01/unet-buildings-autorun-v2"
HF_REVISION = "ec78f888714a093c177e09c23476e083acd1d035"
NUM_OUTPUT_CHANNELS = 4

# Targets and loss of the base training run
LOSS_SHARES = (0.5, 0.25, 0.15, 0.10)  # mask, EDT, boundary, centreness
MSE_SCALE = 20.0  # puts the masked MSE terms on the scale of BCE + Dice
SEP_W0, SEP_SIGMA = 10.0, 4.0  # bonus on background between two buildings
BND_W0, BND_SIGMA = 4.0, 5.0  # bonus around building outlines
IB_DILATE = 2  # px two buildings may be apart and still share a boundary band

OPTIMIZERS = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW, "SGD": torch.optim.SGD}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def download_checkpoint(url: str) -> Path:
    local_path = Path(tempfile.mkdtemp()) / UPath(url).name
    local_path.write_bytes(UPath(url).read_bytes())
    return local_path


def load_hf_weights(device: str) -> tuple[Any, float]:
    """Download best.pth and best_threshold.json from HF; return (state_dict, threshold)."""
    ckpt_path = hf_hub_download(repo_id=HF_REPO, filename="best.pth", revision=HF_REVISION)
    thresh_path = hf_hub_download(repo_id=HF_REPO, filename="best_threshold.json", revision=HF_REVISION)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    with open(thresh_path) as fh:
        threshold = float(json.load(fh).get("threshold", 0.5))
    return state.get("model", state), threshold


def build_model(num_output_channels: int = NUM_OUTPUT_CHANNELS) -> Any:
    return smp.Unet(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=3,
        classes=num_output_channels,
    )


def load_base_model(base_model_weights: str, device: str) -> Any:
    """The network with `base_model_weights` loaded (an hf:// reference or a checkpoint URL or path); randomly
    initialised when it is empty."""
    model = build_model()
    if base_model_weights and base_model_weights.startswith("hf://"):
        state_dict, _ = load_hf_weights(device)
        model.load_state_dict(state_dict, strict=False)
    elif base_model_weights:
        state = torch.load(download_checkpoint(base_model_weights), map_location=device, weights_only=True)
        model.load_state_dict(state.get("model", state), strict=False)
    return model.to(device)


def onnx_bytes(model: Any, chip_size: int) -> bytes:
    """The model as a checked ONNX graph, input (B, 3, H, W) normalised float32 -> output (B, 4, H, W) logits."""
    model = model.cpu().eval()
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
# Data
# ---------------------------------------------------------------------------


class OAMDataset(RasterDataset):
    filename_glob = "OAM-*.tif"
    filename_regex = r"^OAM-(?P<x>\d+)-(?P<y>\d+)-(?P<z>\d+)\.tif$"
    is_image = True
    separate_files = False
    # Chips are RGB or RGBA.
    all_bands = ("red", "green", "blue")


def chips_subset_dir(chips_path: str, names: list[str]) -> str:
    """Directory of symlinks to the named chips (and their .aux.xml sidecars) of `chips_path`."""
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


def build_loader(
    chips_path: str,
    chip_names: list[str],
    labels_path: str,
    chip_size: int,
    length: int,
    batch_size: int = 8,
    split: str = "train",
    seed: int = 42,
) -> DataLoader:
    """Intersect the split's OAM chips with the GeoJSON labels via torchgeo.

    Only `chip_names` enter the raster index, so train windows never read val chips and vice versa.
    """
    oam = OAMDataset(paths=chips_subset_dir(chips_path, chip_names))
    labels = VectorDataset(paths=str(resolve_directory(labels_path, "*.geojson")), crs=CRS.from_epsg(4326), res=oam.res)
    dataset = oam & labels
    if split == "val":
        sampler = GridGeoSampler(dataset, size=chip_size, stride=chip_size, units=Units.PIXELS)
        return DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=stack_samples)
    generator = torch.Generator().manual_seed(seed)
    sampler = RandomGeoSampler(dataset, size=chip_size, length=length, units=Units.PIXELS, generator=generator)
    return DataLoader(dataset, sampler=sampler, batch_size=batch_size, collate_fn=stack_samples)


def normalise_batch(batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """A torchgeo batch as the model sees it: images ImageNet-normalised float32, masks binary long (B, H, W)."""
    images = batch["image"].float() / 255.0
    mean = torch.tensor(decode.IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(decode.IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    # masks from VectorDataset arrive as (B, 1, H, W); clamp to binary 0/1
    return (images - mean) / std, batch["mask"].long().squeeze(1).clamp(0, 1)


# ---------------------------------------------------------------------------
# Targets and loss
# ---------------------------------------------------------------------------


def dist4_targets(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Base-training targets of a binary (H, W) mask: mask, per-building normalised EDT, shared-wall boundary and
    centreness as (4, H, W), and the (H, W) BCE weight map of the mask channel.

    Each building is handled on its bounding box plus IB_DILATE px; every pixel beyond that is background for it, so
    the result equals the full-image computation.
    """
    m = mask.astype(bool)
    lab, n = ndimage.label(m)
    edt, boundary, centre = (np.zeros(m.shape, np.float32) for _ in range(3))
    claimed = np.zeros(m.shape, np.int32)
    for i, bounds in enumerate(ndimage.find_objects(lab), 1):
        window = tuple(slice(max(s.start - IB_DILATE, 0), s.stop + IB_DILATE) for s in bounds)
        inst = lab[window] == i
        d = ndimage.distance_transform_edt(inst)
        edt[window][inst] = d[inst] / d.max()
        # one Gaussian peak at the pole of inaccessibility, which lies inside the building even for an L or a courtyard
        cy, cx = np.unravel_index(int(d.argmax()), d.shape)
        sigma = max(float(np.sqrt(inst.sum())) / 3.0, 1.0)
        yy, xx = np.ogrid[: inst.shape[0], : inst.shape[1]]
        centre[window][inst] = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma**2))[inst]
        # where this building's dilation meets an earlier one's, the two share a boundary band
        grown = ndimage.binary_dilation(inst, iterations=IB_DILATE)
        claim = claimed[window]
        boundary[window][(claim > 0) & (claim != i) & grown] = 1.0
        claim[grown & (claim == 0)] = i
    return np.stack([m.astype(np.float32), edt, boundary, centre]), mask_weights(lab, n)


def mask_weights(lab: np.ndarray, n: int) -> np.ndarray:
    """1 everywhere, plus a bonus near building outlines and on background wedged between two buildings."""
    m = lab > 0
    w = np.ones(lab.shape, np.float32)
    if m.any():
        edge = (m & ~ndimage.binary_erosion(m)) | (ndimage.binary_dilation(m) & ~m)
        w += BND_W0 * np.exp(-(ndimage.distance_transform_edt(~edge) ** 2) / (2.0 * BND_SIGMA**2))
    if n >= 2:
        dist, idx = ndimage.distance_transform_edt(~m, return_indices=True)
        nearest = lab[tuple(idx)]  # the building each background pixel is closest to
        hi = ndimage.maximum_filter(nearest, size=3)
        lo = ndimage.minimum_filter(np.where(nearest > 0, nearest, 10**6), size=3)
        gap = ~m & (hi != lo) & (dist <= np.ceil(3 * SEP_SIGMA))
        w[gap] += SEP_W0 * np.exp(-(dist[gap] ** 2) / (2.0 * SEP_SIGMA**2))
    return w


def batch_targets(masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`dist4_targets` of each (H, W) mask of a (B, H, W) batch, as (B, 4, H, W) targets and (B, H, W) weights."""
    pairs = [dist4_targets(m) for m in masks.cpu().numpy()]
    return torch.from_numpy(np.stack([t for t, _ in pairs])), torch.from_numpy(np.stack([w for _, w in pairs]))


def _bce_dice(logit: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    if weight is not None:
        bce = bce * weight
    p, t = logit.sigmoid().flatten(1), target.flatten(1)
    dice = 1 - (2 * (p * t).sum(1) + 1e-6) / (p.sum(1) + t.sum(1) + 1e-6)
    return bce.mean(dim=[1, 2, 3]).mean() + dice.mean()


def dist4_loss(logits: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The base loss: BCE + Dice with the weight map on the mask, masked MSE on EDT and centreness, BCE + Dice on the
    boundary, mixed in LOSS_SHARES."""
    inside = targets[:, :1]

    def masked_mse(c: int) -> torch.Tensor:
        squared = (logits[:, c : c + 1].sigmoid() - targets[:, c : c + 1]) ** 2
        return (squared * inside).sum() / (inside.sum() + 1e-6)

    mask_share, edt_share, boundary_share, centre_share = LOSS_SHARES
    return (
        mask_share * _bce_dice(logits[:, :1], targets[:, :1], weight.unsqueeze(1))
        + edt_share * MSE_SCALE * masked_mse(1)
        + boundary_share * _bce_dice(logits[:, 2:3], targets[:, 2:3])
        + centre_share * MSE_SCALE * masked_mse(3)
    )


def batch_loss(model: Any, batch: dict[str, Any], device: str) -> torch.Tensor:
    images, masks = normalise_batch(batch)
    targets, weight = batch_targets(masks)
    return dist4_loss(model(images.to(device)), targets.to(device), weight.to(device))


def cosine_schedule(optimizer: Any, epochs: int) -> Any:
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)


def train_step(model: Any, batch: dict[str, Any], optimizer: Any, device: str, max_grad_norm: float) -> float:
    loss = batch_loss(model, batch, device)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
    optimizer.step()
    return loss.item()


def val_loss(model: Any, loader: DataLoader, device: str) -> float:
    model.eval()
    with torch.no_grad():
        total = sum(batch_loss(model, batch, device).item() for batch in loader)
    model.train()
    return total / max(len(loader), 1)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


class TorchSession:
    """The two ONNX session methods `predict` calls, over a torch model, so evaluation decodes as serving does."""

    class _Input:
        name = "input"

    def __init__(self, model: Any, device: str) -> None:
        self.model = model.to(device).eval()
        self.device = device

    def get_inputs(self) -> list[Any]:
        return [self._Input()]

    def run(self, _outputs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        with torch.no_grad():
            x = torch.from_numpy(next(iter(feed.values()))).to(self.device)
            return [self.model(x).cpu().numpy()]


def label_polygons(labels_path: str) -> list[Any]:
    """The polygons of the labels GeoJSON (a file, or a folder of them), in EPSG:4326."""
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


def true_instances(tree: STRtree, polygons: list[Any], transform: Any, crs: Any, size: tuple[int, int]) -> np.ndarray:
    """The label polygons that reach into a chip, painted as instance ids 1..N on its pixel grid (a later polygon
    over an earlier one)."""
    bounds = transform_bounds(crs, "EPSG:4326", *array_bounds(*size, transform))
    shapes = []
    for i, index in enumerate(sorted(tree.query(box(*bounds))), 1):
        geometry = mapping(polygons[index])
        if str(crs) != "EPSG:4326":
            geometry = transform_geom("EPSG:4326", crs, geometry)
        shapes.append((geometry, i))
    if not shapes:
        return np.zeros(size, np.int32)
    return rasterize(shapes, out_shape=size, transform=transform, fill=0, dtype="int32")


def instance_counts(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """One chip's pixel and instance counts for `pooled_scores`; instances match at IoU > 0.5."""
    p, t = int(pred.max()), int(truth.max())
    counts = np.bincount(pred.ravel().astype(np.int64) * (t + 1) + truth.ravel(), minlength=(p + 1) * (t + 1))
    counts = counts.reshape(p + 1, t + 1)
    both = counts[1:, 1:].astype(np.float64)
    area_pred, area_true = counts[1:].sum(1)[:, None], counts[:, 1:].sum(0)[None]
    iou = both / np.maximum(area_pred + area_true - both, 1)
    return {
        "inter": int(((pred > 0) & (truth > 0)).sum()),
        "union": int(((pred > 0) | (truth > 0)).sum()),
        "tp": int((iou > 0.5).sum()),
        "iou_sum": float(iou[iou > 0.5].sum()),
        "n_pred": int((area_pred > 0).sum()),
        "n_true": int((area_true > 0).sum()),
    }


def instance_scores(chips: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """Pixel IoU and instance precision, recall, F1 and panoptic quality, pooled over (predicted, true) instance id
    maps."""
    return pooled_scores(sum_counts({str(i): instance_counts(*chip) for i, chip in enumerate(chips)}))


def pooled_scores(counts: Mapping[str, float]) -> dict[str, float]:
    """Pixel IoU and instance precision, recall, F1 and panoptic quality from summed `instance_counts`."""
    inter, union, tp, iou_sum = (counts.get(key, 0) for key in ("inter", "union", "tp", "iou_sum"))
    n_pred, n_true = counts.get("n_pred", 0), counts.get("n_true", 0)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_true if n_true else 0.0
    return {
        "pixel_iou": inter / union if union else 0.0,
        "instance_precision": precision,
        "instance_recall": recall,
        "instance_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "panoptic_quality": iou_sum / (tp + 0.5 * (n_pred - tp) + 0.5 * (n_true - tp)) if n_pred + n_true else 0.0,
    }


def interval_scores(counts: Mapping[str, float]) -> dict[str, float]:
    """`pooled_scores` for `block_intervals`, raising where recall has no true building to count."""
    if not counts.get("n_true"):
        raise ZeroDivisionError("no true building in these chips")
    return pooled_scores(counts)


def chip_counts(model: Any, device: str, chip_paths: list[Path], polygons: list[Any]) -> dict[str, dict[str, float]]:
    """`instance_counts` of each chip by name, decoded as `predict` decodes with default parameters."""
    session = TorchSession(model, device)
    tree = STRtree(polygons)
    chips = {}
    for path in chip_paths:
        image, _, transform, crs = decode.mosaic([path])
        mask_prob, centreness_prob = decode.sliding_probabilities(session, image, tta=False)
        pred = decode.decode(
            mask_prob,
            centreness_prob,
            decode.DEFAULT_CONFIDENCE_THRESHOLD,
            decode.DEFAULT_SEED_H,
            decode.DEFAULT_MIN_INSTANCE_PX,
        )
        chips[path.name] = instance_counts(pred, true_instances(tree, polygons, transform, crs, pred.shape))
    return chips
