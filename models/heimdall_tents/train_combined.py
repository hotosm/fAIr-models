"""Bounded head-only fine-tuning on explicit, hash-bound train chips."""

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from . import ci_zeeburg as ci
from .fair_data import label_features, read_chip
from .model.core import preprocess_rgb
from .selection import select_head


def checkpoint_hash(module):
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def data_record(paths, labels_path):
    p = Path(labels_path)
    if p.is_dir():
        candidates = sorted(p.glob("*.geojson"))
        if len(candidates) != 1:
            raise ValueError("Exactly one labels GeoJSON is required")
        p = candidates[0]
    return {
        "labels_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "rgb_sha256": {q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in paths},
    }


def masked_loss(logits, target):
    known = target != 255
    if not known.any():
        raise ValueError("All-ignore mask is refused")
    probability = logits.softmax(1)[:, 1][known]
    truth = (target[known] == 1).float()
    ce = torch.nn.functional.cross_entropy(logits, target.long(), ignore_index=255)
    dice = 1 - (2 * (probability * truth).sum() + 1) / (probability.sum() + truth.sum() + 1)
    return ce + dice


def fit(model, paths, labels_path, split, hp):
    epochs = hp.get("epochs", 1)
    seed = hp.get("seed", 42)
    lr = hp.get("learning_rate", 1e-5)
    if (
        type(epochs) is not int
        or not 1 <= epochs <= 20
        or type(seed) is not int
        or seed < 0
        or not math.isfinite(lr)
        or not 0 < lr <= 1e-3
    ):
        raise ValueError("Invalid bounded fine-tune settings")
    batch = hp.get("batch_size", 1)
    if type(batch) is not int or not 1 <= batch <= 8:
        raise ValueError("Batch size must be 1 to 8; sequential accumulation preserves the fixed graph")
    paths = {p.name: p for p in paths}
    train = ci.supervised(split, hp, "train")
    if not train or epochs * len(train) > 200:
        raise ValueError("Training must use 1 to 200 declared updates")
    val = ci.supervised(split, hp, "val")
    test = set(split.get("test_chip_names", []))
    if not val or set(train) & set(val) or test.intersection(train + val):
        raise ValueError("Nonempty, disjoint training and validation sets required")
    features = label_features(Path(labels_path), licensed_complete_grid=hp.get("licensed_complete_grid") is True)
    before = data_record(list(paths.values()), labels_path)
    frozen = {k: checkpoint_hash(getattr(model, k)) for k in ("original", "encoder")}
    head_before = checkpoint_hash(model.head)
    model.eval().requires_grad_(False)
    model.head.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=lr, weight_decay=1e-4)
    order = []
    rng = random.Random(seed)

    def validate():
        total = 0.0
        with torch.inference_mode():
            for name in sorted(val):
                image, mask = read_chip(paths[name], features)
                x = torch.from_numpy(preprocess_rgb(image)[None])
                y = torch.from_numpy(mask[None]).long()
                total += float(masked_loss(model(x), y))
        return total / len(val)

    def train_epoch():
        total = 0.0
        names = sorted(train)
        rng.shuffle(names)
        for offset in range(0, len(names), batch):
            group = names[offset : offset + batch]
            optimizer.zero_grad(set_to_none=True)
            group_loss = 0.0
            for name in group:
                image, mask = read_chip(paths[name], features)
                if not (mask != 255).any():
                    raise ValueError("All-ignore training chip is refused")
                x = torch.from_numpy(preprocess_rgb(image)[None])
                y = torch.from_numpy(mask[None]).long()
                loss = masked_loss(model(x), y)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                (loss / len(group)).backward()
                group_loss += float(loss.detach()) / len(group)
                order.append(name)
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0)
            optimizer.step()
            total += group_loss * len(group)
        return total / len(names)

    selection = select_head(model.head, epochs, train_epoch, validate)

    assert before == data_record(list(paths.values()), labels_path), "Input bytes changed during training"
    assert all(checkpoint_hash(getattr(model, k)) == v for k, v in frozen.items()), "A frozen branch changed"
    record = {
        "author": "Heimdall Research",
        "updates": epochs * math.ceil(len(train) / batch),
        "train_visits": order,
        "distinct_train_inputs": len(set(order)),
        "training_data": before,
        "split_sha256": hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest(),
        "config_sha256": hashlib.sha256(json.dumps(hp, sort_keys=True).encode()).hexdigest(),
        **selection,
        "head_changed": checkpoint_hash(model.head) != head_before,
        "frozen_branches_unchanged": True,
        "test_split_used_for_training": False,
    }
    if ci.applies(split, hp):
        record.update(scope=ci.SCOPE, supervised_train=train, supervised_val=val)
    return model.eval().requires_grad_(False), record


def score(model, paths, labels_path, names, *, licensed_complete_grid=False):
    features = label_features(Path(labels_path), licensed_complete_grid=licensed_complete_grid)
    paths = {p.name: p for p in paths}
    counts = np.zeros(4, np.int64)
    if not names:
        raise ValueError("Empty evaluation split")
    model.eval()
    with torch.inference_mode():
        for name in names:
            image, y = read_chip(paths[name], features)
            known = y != 255
            if not known.any():
                raise ValueError("All-ignore evaluation chip is refused")
            x = torch.from_numpy(preprocess_rgb(image)[None])
            p = model(x).softmax(1)[0, 1].numpy() >= 0.5
            counts += np.bincount(2 * y[known] + p[known], minlength=4)
    _tn, fp, fn, tp = map(int, counts)
    union = tp + fp + fn
    return {
        "tent_iou": tp / union if union else 0.0,
        "tent_dice": 2 * tp / (2 * tp + fp + fn) if union else 0.0,
        "tent_recall": tp / (tp + fn) if tp + fn else 0.0,
    }, dict(zip(("tn", "fp", "fn", "tp"), map(int, counts), strict=True))
