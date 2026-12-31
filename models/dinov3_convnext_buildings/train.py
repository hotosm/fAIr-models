"""Fine-tuning the decoder on a fAIr dataset, and scoring a model on chips.

The decoder trains, its output head (a 1x1 convolution) at the learning rate and the rest at `DECODER_LR_SCALE` of it;
the encoder is frozen. Each
epoch draws `samples_per_epoch` 256 px windows of the train chips, randomly flipped and rotated by multiples of 90°. The
loss is the one the base model was trained with: soft BCE + dice on the interior and the perimeter, and squared error on
the vector, weighted 1 : 2 : 4. The training loss also has `l2_to_base` times the sum of the squared changes to the
decoder's weights (base-L2), which keeps the decoder near the base model's; AdamW's weight decay still pulls toward
0. The val loss, without base-L2, is checked before training and after every epoch, and the decoder with the lowest val
loss is kept.
"""

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import shapely
import torch
import torch.nn.functional as F
from torch import Tensor

from fair.stac.splits import sum_counts

from . import data, outlines, post
from .net import CHIP, SIZE, BuildingNet
from .targets import targets

SEED = 0
VAL_BATCH = 16
# The decoder below its output head learns at this share of the learning rate.
DECODER_LR_SCALE = 0.1


@dataclass
class Samples:
    images: np.ndarray  # (N, 256, 256, 3) uint8
    targets: np.ndarray  # (N, 4, 256, 256) uint8: interior, perimeter, (vector + 1) / 2 in x and y
    valid: np.ndarray  # (N, 256, 256) uint8: 1 on the image, 0 on the padding


@dataclass
class Fit:
    losses: list[list[float]] = field(default_factory=list)  # the training loss of every step, per epoch
    validations: list[float] = field(default_factory=list)  # the val loss before training and after each epoch
    chosen: int = 0  # the epoch whose decoder is kept (0: the base model's)


def device() -> torch.device:
    if torch.cuda.is_available() and os.environ.get("FAIR_FORCE_CPU") != "1":
        return torch.device("cuda")
    return torch.device("cpu")


def bfloat16(dev: torch.device) -> bool:
    """Whether to autocast to bfloat16: only on GPUs that run it natively; cuDNN on a T4 lacks some of its kernels."""
    return dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)


def samples(chips_dir: Path, names: Sequence[str], labels: data.Labels) -> Samples:
    """The 256 px windows of the chips `names` side by side, the last of a side padded, with their targets."""
    images, maps, valid = [], [], []
    for name in names:
        image = data.at_model_gsd(data.read(chips_dir / name))
        polygons = labels.in_pixels(image, 1.0)
        h, w, _ = image.rgb.shape
        for r in range(0, h, CHIP):
            for c in range(0, w, CHIP):
                part = image.rgb[r : r + CHIP, c : c + CHIP]
                window = np.zeros((CHIP, CHIP, 3), np.uint8)
                window[: part.shape[0], : part.shape[1]] = part
                seen = np.zeros((CHIP, CHIP), np.uint8)
                seen[: part.shape[0], : part.shape[1]] = 1
                moved = shapely.transform(polygons, lambda xy, r=r, c=c: xy - (c, r)) if len(polygons) else []
                images.append(window)
                maps.append(targets(list(moved), CHIP))
                valid.append(seen)
    if not images:
        raise ValueError("no chips to train on")
    return Samples(np.stack(images), np.stack(maps), np.stack(valid))


def _soft(logits: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Soft BCE + dice of one map (B, 1, H, W). `valid` masks the padding."""
    area = valid.sum().clamp(min=1e-6)
    prob = torch.sigmoid(logits)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum() / area
    dice = (2 * (prob * target * valid).sum() + 1) / ((prob * valid).sum() + (target * valid).sum() + 1)
    return bce + 1 - dice


def loss_fn(logits: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Soft BCE + dice on the interior and 2 x on the perimeter, plus 4 x squared error on the vector inside buildings.
    `valid` masks the padding."""
    want, got = target[:, 2:4] * 2 - 1, torch.sigmoid(logits[:, 2:4]) * 2 - 1
    inside = (want.square().sum(1, keepdim=True) > 0.25).float() * valid
    vector = ((got - want).square().sum(1, keepdim=True) * inside).sum() / inside.sum().clamp(min=1e-6)
    interior = _soft(logits[:, 0:1], target[:, 0:1], valid)
    return interior + 2 * _soft(logits[:, 1:2], target[:, 1:2], valid) + 4 * vector


def distance_to_base(parameters: Sequence[Tensor], base: Sequence[Tensor]) -> Tensor:
    """The sum of the squared differences between `parameters` and the base model's `base`."""
    return torch.stack([(p - b).square().sum() for p, b in zip(parameters, base, strict=True)]).sum()


def to_device(s: Samples, index: np.ndarray | slice, dev: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """The windows `index` as normalised images (B, 3, H, W), targets in [0, 1] and valid (B, 1, H, W) on `dev`."""
    x = torch.from_numpy(np.ascontiguousarray(s.images[index].transpose(0, 3, 1, 2))).to(dev).float() / 255
    mean = torch.tensor(data.MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(data.STD, device=dev).view(1, 3, 1, 1)
    maps = torch.from_numpy(s.targets[index]).to(dev).float() / 255
    return (x - mean) / std, maps, torch.from_numpy(s.valid[index]).to(dev).float()[:, None]


def augment(x: Tensor, maps: Tensor, valid: Tensor, rng: np.random.Generator) -> tuple[Tensor, Tensor, Tensor]:
    """One of the 8 combinations of flips and 90° rotations, the same for the whole batch. The vector targets are
    flipped and rotated with it."""
    if rng.random() < 0.5:  # mirror left to right: the x of the vector changes sign
        x, maps, valid = x.flip(3), maps.flip(3), valid.flip(3)
        maps = torch.stack([maps[:, 0], maps[:, 1], 1 - maps[:, 2], maps[:, 3]], 1)
    if rng.random() < 0.5:  # mirror top to bottom: the y changes sign
        x, maps, valid = x.flip(2), maps.flip(2), valid.flip(2)
        maps = torch.stack([maps[:, 0], maps[:, 1], maps[:, 2], 1 - maps[:, 3]], 1)
    if rng.random() < 0.5:  # transpose: x and y swap
        x, maps, valid = x.transpose(2, 3), maps.transpose(2, 3)[:, [0, 1, 3, 2]], valid.transpose(2, 3)
    return x, maps, valid


@torch.no_grad()
def validate(net: BuildingNet, val: Samples, dev: torch.device) -> float:
    """The loss on the val windows, a mean over the windows."""
    net.eval()
    total = 0.0
    for first in range(0, len(val.images), VAL_BATCH):
        x, maps, valid = to_device(val, slice(first, first + VAL_BATCH), dev)
        with torch.autocast(dev.type, torch.bfloat16, enabled=bfloat16(dev)):
            logits = net(x)
        total += float(loss_fn(logits.float(), maps, valid)) * len(x)
    net.train()
    return total / len(val.images)


def fit(
    net: BuildingNet,
    train: Samples,
    val: Samples | None,
    epochs: int,
    samples_per_epoch: int,
    batch_size: int,
    learning_rate: float = 2e-4,
    weight_decay: float = 1e-4,
    l2_to_base: float = 3e-3,
    patience: int = 0,
    on_epoch: Callable[[int, float, float | None], None] | None = None,
) -> Fit:
    """Train the decoder of `net` on `train` and keep the decoder of the epoch with the lowest loss on `val` (without
    `val`, the last epoch's). With `val` and `patience` > 0, stop early once `patience` epochs in a row
    have not lowered the val loss. The learning rate schedule still spans `epochs`. `on_epoch(epoch, train loss, val
    loss)` follows each epoch."""
    dev = device()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net.to(dev).train()
    net.requires_grad_(False)
    tuned = net.decoder.requires_grad_(True)
    head = list(tuned.head.parameters())
    rest = [p for p in tuned.parameters() if all(p is not h for h in head)]
    parameters = head + rest
    base = [p.detach().clone() for p in parameters]
    groups = [{"params": head}, {"params": rest, "lr": learning_rate * DECODER_LR_SCALE}]
    optimizer = torch.optim.AdamW(groups, lr=learning_rate, weight_decay=weight_decay)
    steps = math.ceil(samples_per_epoch / batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, epochs * steps))
    result = Fit()
    best = {k: v.detach().clone() for k, v in tuned.state_dict().items()}
    if val is not None:
        result.validations.append(validate(net, val, dev))

    for epoch in range(1, epochs + 1):
        losses = []
        for _ in range(steps):
            x, maps, valid = augment(*to_device(train, rng.integers(len(train.images), size=batch_size), dev), rng)
            with torch.autocast(dev.type, torch.bfloat16, enabled=bfloat16(dev)):
                logits = net(x)
            loss = loss_fn(logits.float(), maps, valid) + l2_to_base * distance_to_base(parameters, base)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        result.losses.append(losses)
        value = validate(net, val, dev) if val is not None else None
        if value is None or value < min(result.validations):
            best = {k: v.detach().clone() for k, v in tuned.state_dict().items()}
            result.chosen = epoch
        if value is not None:
            result.validations.append(value)
        if on_epoch is not None:
            on_epoch(epoch, float(np.mean(losses)), value)
        if val is not None and patience > 0 and epoch - result.chosen >= patience:
            break
    tuned.load_state_dict(best)
    net.requires_grad_(False)
    return result


def loss_history(result: Fit) -> tuple[list[float], list[float]]:
    """The mean training loss and the val loss of each epoch."""
    return [float(np.mean(e)) for e in result.losses], result.validations[1:]


def torch_runner(net: BuildingNet) -> post.Run:
    dev = device()
    net.to(dev).eval()

    def run(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net.probabilities(torch.from_numpy(x).to(dev)).cpu().numpy()

    return run


def instance_ids(polygons: Sequence | np.ndarray, h: int, w: int) -> np.ndarray:
    """The polygons (in px of an h x w map) painted as ids 1..N, a later one over an earlier one."""
    out = np.zeros((h, w), np.int32)
    for i, polygon in enumerate(polygons, 1):
        for part in getattr(polygon, "geoms", [polygon]):
            if part.geom_type == "Polygon" and not part.is_empty:
                ring = np.round((np.asarray(part.exterior.coords) - 0.5) * 16).astype(np.int32)
                cv2.fillPoly(out, [ring], i, shift=4)
    return out


def chip_maps(
    run: post.Run, chips_dir: Path, names: Sequence[str], labels: data.Labels, stride: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each chip, the network's maps and the true instance ids at their resolution. The network runs once here, so
    `score` can try many settings on the result."""
    out = []
    for name in names:
        image = data.at_model_gsd(data.read(chips_dir / name))
        maps = post.predict_maps(run, image.rgb, stride)
        out.append((maps, instance_ids(labels.in_pixels(image, SIZE / CHIP), *maps.shape[1:])))
    return out


def chip_counts(maps: np.ndarray, truth: np.ndarray, settings: post.Settings) -> dict[str, float]:
    """One chip's pixel and instance counts for `pooled_scores`; instances match at IoU > 0.5."""
    pred = outlines.instance_map(maps, **settings.flow())
    p, t = int(pred.max()), int(truth.max())
    pairs = np.bincount(pred.ravel().astype(np.int64) * (t + 1) + truth.ravel(), minlength=(p + 1) * (t + 1))
    pairs = pairs.reshape(p + 1, t + 1)
    both = pairs[1:, 1:].astype(np.float64)
    area_pred, area_true = pairs[1:].sum(1)[:, None], pairs[:, 1:].sum(0)[None]
    iou = both / np.maximum(area_pred + area_true - both, 1)
    return {
        "inter": int(((pred > 0) & (truth > 0)).sum()),
        "union": int(((pred > 0) | (truth > 0)).sum()),
        "tp": int((iou > 0.5).sum()),
        "iou_sum": float(iou[iou > 0.5].sum()),
        "n_pred": int((area_pred > 0).sum()),
        "n_true": int((area_true > 0).sum()),
    }


def score(chips: Sequence[tuple[np.ndarray, np.ndarray]], settings: post.Settings) -> dict[str, float]:
    """Pixel IoU and instance precision, recall, F1 and panoptic quality of `settings` on `chip_maps`, pooled over the
    chips."""
    counts = {str(i): chip_counts(maps, truth, settings) for i, (maps, truth) in enumerate(chips)}
    return pooled_scores(sum_counts(counts))


def pooled_scores(counts: Mapping[str, float]) -> dict[str, float]:
    """Pixel IoU and instance precision, recall, F1 and panoptic quality from summed `chip_counts`."""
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
