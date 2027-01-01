"""Fine-tuning and evaluation with the recipe of the base model's training run (R5).

AdamW (decoder at the learning rate, the 4 unfrozen ViT blocks at 0.1x), OneCycle with 2% warmup, gradient clipping
at 1.0, AMP on CUDA, EMA of the weights (decay 0.998, 200-step warmup, float buffers averaged). Validation uses the
EMA weights; the best epoch by val IoU is kept, and the base weights are kept if no epoch beats them. Augmentation is
the R5 base geometric pipeline only (augment.py). Two things differ from R5: the decoder's batch norm stays in eval
mode (net.py), and chips are drawn by a plain shuffle, because R5's weighted sampler needs per-chip water types that
a user's labels don't have.
"""

import copy
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from . import augment, data, targets
from .net import WaterSegmenter

ENCODER_LR_MULT = 0.1
WEIGHT_DECAY = 0.01
PCT_START = 0.02
GRAD_CLIP = 1.0
EMA_DECAY = 0.998
EMA_WARMUP_STEPS = 200
QUICK_VAL_THRESHOLD = 0.5  # epoch selection, as in R5; the inference threshold is chosen afterwards


def device() -> str:
    if os.environ.get("FAIR_FORCE_CPU") == "1":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Sample:
    name: str
    rgb: np.ndarray  # (256, 256, 3) uint8
    mask: np.ndarray  # (256, 256) bool
    valid: np.ndarray  # (256, 256) bool


def _to_chip_size(a: np.ndarray, fill: Any = 0) -> np.ndarray:
    """Centre-crop or pad (with `fill`) the first two axes to data.CHIP."""
    h, w = a.shape[:2]
    top, left = max((h - data.CHIP) // 2, 0), max((w - data.CHIP) // 2, 0)
    a = a[top : top + data.CHIP, left : left + data.CHIP]
    h, w = a.shape[:2]
    if h == w == data.CHIP:
        return a
    out = np.full((data.CHIP, data.CHIP, *a.shape[2:]), fill, a.dtype)
    out[:h, :w] = a
    return out


def samples(chips_dir: Path, names: list[str], labels: data.Labels) -> list[Sample]:
    """The named chips with their rasterised labels and nodata masks."""
    out = []
    for name in names:
        chip = data.read(chips_dir / name)
        mask = labels.mask(chip)
        rgb, mask = _to_chip_size(chip.rgb), _to_chip_size(mask, False)
        out.append(Sample(name, rgb, mask, data.valid_mask(rgb)))
    return out


class ChipDataset(Dataset):
    """image, mask, boundary, distance, valid_mask. `augment` applies the R5 base geometric pipeline."""

    def __init__(self, items: list[Sample], augment_draws: bool, seed: int = 0) -> None:
        self.items, self.augment, self.seed, self.draw = items, augment_draws, seed, 0

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        s = self.items[i]
        img, mask, valid = s.rgb.astype(np.float32) / 255.0, s.mask, s.valid
        if self.augment:
            self.draw += 1
            rng = np.random.default_rng((self.seed, i, self.draw, torch.initial_seed() % 2**32))
            img, mask, valid, _ = augment.base_geometric(img, mask, valid, rng)
        return {
            "image": torch.from_numpy(data.normalise(img)),
            "mask": torch.from_numpy(mask.astype(np.float32)),
            "boundary": torch.from_numpy(targets.boundary_band(mask)),
            "distance": torch.from_numpy(targets.signed_distance(mask)),
            "valid_mask": torch.from_numpy(valid.astype(np.float32)),
        }


class ModelEMA:
    """EMA of the weights and float buffers; integer buffers are copied. decay_t = decay * (1 - exp(-t / warmup))."""

    def __init__(self, model: nn.Module, decay: float = EMA_DECAY, warmup_steps: int = EMA_WARMUP_STEPS) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.warmup_steps, self.step = decay, warmup_steps, 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        d = self.decay * (1 - math.exp(-self.step / self.warmup_steps)) if self.warmup_steps else self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1 - d)
            else:
                v.copy_(src)


def _to(batch: dict[str, torch.Tensor], dev: str) -> dict[str, torch.Tensor]:
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict_probs(model: WaterSegmenter, items: list[Sample], batch_size: int = 8) -> tuple[Any, Any, Any, float]:
    """Water probabilities (N, H, W) float32, ground truth and valid masks (bool), and the epoch loss."""
    dev = next(model.parameters()).device.type
    model.eval()
    loader = DataLoader(ChipDataset(items, augment_draws=False), batch_size=batch_size, shuffle=False)
    probs, gts, valids, loss = [], [], [], targets.EpochLoss()
    for batch in loader:
        batch = _to(batch, dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
            out = model(batch["image"])
        loss.add(out, batch)
        probs.append(torch.sigmoid(out[0][:, 0].float()).cpu().numpy())
        gts.append((batch["mask"] > 0.5).cpu().numpy())
        valids.append((batch["valid_mask"] > 0.5).cpu().numpy())
    if not probs:
        empty = np.zeros((0, data.CHIP, data.CHIP))
        return empty.astype(np.float32), empty.astype(bool), empty.astype(bool), 0.0
    return np.concatenate(probs), np.concatenate(gts), np.concatenate(valids), loss.result()


def val_iou(model: WaterSegmenter, items: list[Sample], batch_size: int) -> tuple[float, float]:
    """(val loss, val IoU at QUICK_VAL_THRESHOLD)."""
    probs, gt, valid, loss = predict_probs(model, items, batch_size)
    return loss, targets.scores(*targets.counts(probs >= QUICK_VAL_THRESHOLD, gt, valid))["iou"]


@dataclass
class FitResult:
    improved: bool
    best_epoch: int  # 0 = the base weights
    base_val_iou: float
    best_val_iou: float
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_iou: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "improved": self.improved,
            "best_epoch": self.best_epoch,
            "epochs_run": len(self.train_loss),
            "base_val_iou": self.base_val_iou,
            "best_val_iou": self.best_val_iou,
        }


def fit(
    model: WaterSegmenter,
    train_items: list[Sample],
    val_items: list[Sample],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int,
    seed: int = 42,
    on_epoch: Callable[[int, float, float, float], None] | None = None,
) -> FitResult:
    """Fine-tune `model` in place. On return it holds the best EMA weights, or the base weights if no epoch beat them
    on val IoU."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device()
    model.to(dev)
    use_amp = dev == "cuda"
    keep = model.trainable_names()
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k in keep}

    _, base_iou = val_iou(model, val_items, batch_size)
    result = FitResult(improved=False, best_epoch=0, base_val_iou=base_iou, best_val_iou=base_iou)

    dec = [p for n, p in model.named_parameters() if n.startswith("decoder.")]
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": dec, "lr": learning_rate}, {"params": enc, "lr": learning_rate * ENCODER_LR_MULT}],
        weight_decay=WEIGHT_DECAY,
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        ChipDataset(train_items, augment_draws=True, seed=seed),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        drop_last=len(train_items) > batch_size,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[learning_rate, learning_rate * ENCODER_LR_MULT],
        total_steps=max(1, epochs * len(train_loader)),
        pct_start=PCT_START,
        div_factor=25.0,
        final_div_factor=1e4,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = ModelEMA(model)
    best_state, bad = None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = _to(batch, dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(batch["image"])
            loss = targets.total_loss(out, batch)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(dec + enc, GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            running += float(loss.item())
        v_loss, v_iou = val_iou(ema.ema, val_items, batch_size)
        result.train_loss.append(running / max(len(train_loader), 1))
        result.val_loss.append(v_loss)
        result.val_iou.append(v_iou)
        if on_epoch:
            on_epoch(epoch, result.train_loss[-1], v_loss, v_iou)
        if v_iou > result.best_val_iou:
            result.best_val_iou, result.best_epoch, result.improved, bad = v_iou, epoch, True, 0
            best_state = {k: v.detach().clone() for k, v in ema.ema.state_dict().items() if k in keep}
        else:
            bad += 1
            if patience and bad >= patience:
                break

    model.load_state_dict(best_state if best_state is not None else base_state, strict=False)
    return result


def evaluate(
    model: WaterSegmenter, items: list[Sample], threshold: float, min_area_px: int, batch_size: int = 8
) -> dict[str, float]:
    probs, gt, valid, _ = predict_probs(model, items, batch_size)
    return targets.metrics(probs, gt, valid, threshold, min_area_px)
