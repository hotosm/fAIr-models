"""Seeded, ignore-aware roof training."""

import random
import time
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import CLASS_NAMES


@dataclass
class TrainingSettings:
    """Small training configuration with CPU-safe defaults."""

    epochs: int = 30
    batch_size: int = 4
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    val_ratio: float = 0.2
    split_seed: int = 42
    seed: int = 42
    unlabelled_as_non_roof: bool = False
    class_weights: bool = True
    class_weight_cap: float = 10.0
    fusion: bool = True
    scheduler: str = "cosine"
    max_grad_norm: float = 1.0
    num_workers: int = 0

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.num_workers < 0:
            raise ValueError("Invalid epochs, batch size or worker count")
        if self.scheduler not in {"cosine", "none"}:
            raise ValueError("scheduler must be cosine or none")
        if any(not np.isfinite(v) or v <= 0 for v in (self.learning_rate, self.class_weight_cap, self.max_grad_norm)):
            raise ValueError("Learning rate, weight cap and gradient norm must be positive and finite")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Invalid weight decay")


def seed_everything(seed: int) -> None:
    """Seed initialization, shuffling and inexpensive deterministic CUDA flags."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def class_weights_from_counts(counts: Any, cap: float = 10.0) -> np.ndarray:
    """Capped inverse frequency; unsupported classes receive zero weight."""
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 1 or np.any(~np.isfinite(counts)) or np.any(counts < 0) or not np.isfinite(cap) or cap <= 0:
        raise ValueError("Expected finite non-negative counts and a positive cap")
    weights = np.zeros_like(counts, dtype=np.float32)
    present = counts > 0
    if present.any():
        weights[present] = np.minimum(cap, counts.sum() / (present.sum() * counts[present]))
    return weights


def loss_target(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Exclude outside-footprint pixels only for items with a supplied mask."""
    target = batch["target"].clone()
    outside = (batch["has_footprint"][:, None, None] == 1) & (batch["footprint"][:, 0] == 0)
    return target.masked_fill(outside, 255)


def train(
    model: nn.Module, train_dataset: Any, settings: TrainingSettings, device: Any, on_epoch: Any = None
) -> dict[str, Any]:
    """Train only trainable parameters and return losses and step timing."""
    seed_everything(settings.seed)
    if hasattr(train_dataset, "rng"):
        train_dataset.rng = np.random.default_rng(settings.seed)
    device = torch.device(device)
    model.to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=settings.learning_rate, weight_decay=settings.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings.epochs)
    rng = getattr(train_dataset, "rng", None)
    rng_state = deepcopy(rng.bit_generator.state) if rng is not None else None
    counts = np.zeros(6, dtype=np.int64)
    for batch in DataLoader(train_dataset, batch_size=settings.batch_size):
        target = loss_target(batch).numpy()
        counts += np.bincount(target[target != 255], minlength=6)
    if rng is not None:
        rng.bit_generator.state = rng_state
    weights = torch.as_tensor(class_weights_from_counts(counts, settings.class_weight_cap), device=device)
    loader = DataLoader(
        train_dataset,
        batch_size=settings.batch_size,
        shuffle=True,
        num_workers=settings.num_workers,
        generator=torch.Generator().manual_seed(settings.seed),
    )
    history, steps = [], 0
    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    pretrained = {m for m in norms if m.num_batches_tracked}
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    started = time.perf_counter()
    for _ in range(settings.epochs):
        model.train()
        total, batches = 0.0, 0
        for raw in loader:
            batch = {k: v.to(device) for k, v in raw.items()}
            target = loss_target(batch)
            if not (target != 255).any():
                continue
            for module in norms:
                module.train(module not in pretrained and batch["image"].shape[0] > 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(batch["image"], batch["footprint"], batch["has_footprint"])
                loss = nn.functional.cross_entropy(
                    logits, target, weight=weights if settings.class_weights else None, ignore_index=255
                )
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(parameters, settings.max_grad_norm, error_if_nonfinite=False)
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach().item()
            batches += 1
            steps += 1
        if not batches:
            raise ValueError("No supervised training batches")
        history.append(total / batches)
        if on_epoch is not None:
            on_epoch(len(history), history[-1])
        if settings.scheduler == "cosine":
            scheduler.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "loss_history": history,
        "epochs": settings.epochs,
        "steps": steps,
        "seconds_per_training_step": (time.perf_counter() - started) / steps,
        "class_counts": counts.tolist(),
        "class_weights": weights.cpu().tolist(),
    }


def dependency_versions() -> dict[str, str]:
    """Record installed versions without importing heavyweight libraries."""
    return {name: version(name) for name in ("torch", "terratorch", "rasterio", "numpy", "geopandas", "onnxruntime")}


def model_metadata(weight_provenance: Any = None, model_id: str = "roof-material-segmentation") -> dict[str, Any]:
    """Build metadata required by checkpoints and ONNX exports."""
    return {
        "model_id": model_id,
        "class_set": {i: CLASS_NAMES[i] for i in range(6)},
        "weight_provenance": weight_provenance or [],
    }
