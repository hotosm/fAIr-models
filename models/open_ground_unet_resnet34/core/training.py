import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

from .config import IGNORE, NUM_CLASSES, TRAINING_DEFAULTS, settings
from .model import checkpoint_bytes, load_model


def criterion(logits, target, dice_weight=0.2):
    valid = target != IGNORE
    if not valid.any():
        return None
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
    probabilities = logits.float().softmax(1) * valid[:, None]
    reference = F.one_hot(target.masked_fill(~valid, 0), NUM_CLASSES)
    reference = reference.permute(0, 3, 1, 2).float() * valid[:, None]
    axes = (0, 2, 3)
    present = reference.sum(axes) > 0
    dice = (2 * (probabilities * reference).sum(axes) + 1e-6) / (probabilities.sum(axes) + reference.sum(axes) + 1e-6)
    return (1 - dice_weight) * ce + dice_weight * (1 - dice[present].mean())


def score_model(model, dataset, device):
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    losses = []
    model.eval()
    with torch.inference_mode():
        for image, target in DataLoader(dataset, batch_size=1):
            image, target = image.to(device), target.to(device)
            valid = target != IGNORE
            if not valid.any():
                continue
            logits = model(image)
            losses.append(float(criterion(logits, target)))
            encoded = (target[valid] * NUM_CLASSES + logits.argmax(1)[valid]).cpu().numpy()
            confusion += np.bincount(encoded, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
    if not losses:
        raise ValueError("The split contains no labeled, valid pixels")
    union = confusion[0].sum() + confusion[:, 0].sum() - confusion[0, 0]
    return {
        "loss": float(np.mean(losses)),
        "candidate_iou": float(confusion[0, 0] / union) if union else 0.0,
    }


def fit(base_checkpoint, train_data, val_data, hyperparameters, on_epoch=None):
    """Fine-tune from released weights, selecting checkpoints on validation only."""
    if set(train_data.paths) & set(val_data.paths):
        raise ValueError("Training and validation chips must be disjoint")
    hp = settings(hyperparameters, TRAINING_DEFAULTS)
    random.seed(hp["split_seed"])
    np.random.seed(hp["split_seed"])
    torch.manual_seed(hp["split_seed"])
    device = torch.device("cuda" if torch.cuda.is_available() and os.getenv("FAIR_FORCE_CPU") != "1" else "cpu")
    model = load_model(base_checkpoint).to(device)
    best_score = score_model(model, val_data, device)["candidate_iou"]
    best_weights = checkpoint_bytes(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": hp["learning_rate"] / 5},
            {"params": model.decoder.parameters(), "lr": hp["learning_rate"]},
            {
                "params": model.segmentation_head.parameters(),
                "lr": hp["learning_rate"] * 10,
            },
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=1024.0)
    generator = torch.Generator().manual_seed(hp["split_seed"])
    sampler = (
        RandomSampler(
            train_data,
            replacement=True,
            num_samples=hp["samples_per_epoch"],
            generator=generator,
        )
        if hp["samples_per_epoch"]
        else None
    )
    loader = DataLoader(
        train_data,
        batch_size=hp["batch_size"],
        sampler=sampler,
        shuffle=sampler is None,
        generator=generator,
        num_workers=0,
    )
    history = {"train_loss": [], "val_loss": []}
    stale = 0

    def update(count):
        scaler.unscale_(optimizer)
        # Normalize by supervised batches, including a short final accumulation group.
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(count)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        return int(scaler.get_scale() >= previous_scale)

    for epoch in range(hp["epochs"]):
        model.train()
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(epoch >= 2)
        if epoch < 2:
            model.encoder.eval()
        for layer in model.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()
        optimizer.zero_grad(set_to_none=True)
        losses, accumulated, updates = [], 0, 0
        for image, target in loader:
            image, target = image.to(device), target.to(device)
            if not (target != IGNORE).any():
                continue
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(image), target)
            if not torch.isfinite(loss):
                raise ValueError("Training produced a non-finite loss")
            scaler.scale(loss).backward()
            losses.append(float(loss.detach()))
            accumulated += 1
            if accumulated == 8:
                updates += update(accumulated)
                accumulated = 0
        if accumulated:
            updates += update(accumulated)
        if not losses or not updates:
            raise ValueError("Training completed no supervised optimizer updates")
        validation = score_model(model, val_data, device)
        if validation["candidate_iou"] > best_score:
            best_score, best_weights = (
                validation["candidate_iou"],
                checkpoint_bytes(model),
            )
            stale = 0
        else:
            stale += 1
        scheduler.step(validation["candidate_iou"])
        history["train_loss"].append(float(np.mean(losses)))
        history["val_loss"].append(validation["loss"])
        if on_epoch:
            on_epoch(epoch, history["train_loss"][-1], validation)
        if stale >= 8:
            break
    return best_weights, history
