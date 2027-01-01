"""A bounded correction on two frozen probability maps. No encoder backpropagation."""

import hashlib
from collections import Counter

import numpy as np
import torch
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.transform import array_bounds
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union
from torch import nn
from torch.nn import functional as F

from .model.core import preprocess_rgb
from .model.postprocess import tent_polygons
from .object_eval import compare_objects, object_metrics
from .reviewed import BASE, materialize, profile, require, stable


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(5, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, dilation=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(12, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, a, b):
        f = torch.cat((x, (2 * a - 1).unsqueeze(1), (2 * b - 1).unsqueeze(1)), dim=1)
        delta = 2 * torch.tanh(self.net(f)[:, 0] * 0.5)
        p = (a + b) * 0.5
        base = torch.stack((1 - p, p), 1).clamp_min(1e-30).log()
        return torch.stack((base[:, 0], base[:, 1] + delta), 1)


def frozen_hash(model):
    h = hashlib.sha256()
    for name, v in sorted(model.state_dict().items()):
        if not name.startswith("correction."):
            h.update(name.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def features(model, item):
    x = torch.from_numpy(preprocess_rgb(item["rgb"])[None])
    with torch.no_grad():
        a, b = model.frozen_maps(x)
    require(a.shape == b.shape == (1, 256, 256) and torch.isfinite(a + b).all(), "invalid frozen maps")
    return x, a, b


def group(kind):
    return "positive" if kind in ("tent", "fabric") else "negative"


def weights(rows):
    count = Counter((item["site"], group(kind)) for _, item in rows for kind, _ in item["windows"])
    if all(item.get("uniform_regions") for _, item in rows):
        require(len({k[0] for k in count}) == 1, "one spatial block per arm")
        return {k: 1.0 / sum(count.values()) for k in count}
    classes = Counter(site for site, _ in count)
    return {k: 1.0 / (len(classes) * classes[k[0]] * v) for k, v in count.items()}


def loss(logits, item, units):
    y = torch.from_numpy(item["y"])
    margin = logits[0, 1] - logits[0, 0]
    out = margin.new_zeros(())
    for kind, area in item["windows"]:
        target = y[area]
        good = target != 255
        require(bool(good.any()), "empty window")
        z = margin[area][good]
        truth = target[good].float()
        term = F.binary_cross_entropy_with_logits(z, truth)
        if kind == "tent":
            p = z.sigmoid()
            inter = (truth * p).sum()
            union = (truth + p - truth * p).sum()
            term = term + 1 - (inter + 1) / (union + 1)
        out = out + term * units[(item["site"], group(kind))]
    require(bool(torch.isfinite(out)), "nonfinite loss")
    return out


def stats(prob, item):
    y = item["y"]
    good = y != 255
    require(prob.shape == y.shape and np.isfinite(prob).all(), "probability")
    hist = np.bincount(2 * y[good] + (prob[good] >= 0.5), minlength=4)
    grid = item["grid"]
    fn = Transformer.from_crs(4326, 3857, always_xy=True).transform
    epsg = item.get("epsg", 4326)

    def project(g):
        return transform(fn, g) if epsg == 4326 else g

    domain = project(box(*array_bounds(256, 256, grid)))
    ignore = unary_union([project(shape(g)) for g, v in shapes((y == 255).astype("uint8"), transform=grid) if v == 1])
    truth = [{"geometry": transform(fn, g), "class": 1} for g in item["truth"]]
    polys = tent_polygons(prob, grid, f"EPSG:{epsg}", confidence_threshold=0.5, min_pixels=50)
    pred = [{"geometry": transform(fn, shape(f["geometry"])), "class": 1} for f in polys]
    result = compare_objects(truth, pred, domain, ignore)
    require(result["censored_truth"] == 0 and result["tp"] + result["fn"] == len(truth), "ineligible truth")
    return {
        **{k: int(result[k]) for k in ("tp", "fp", "fn", "censored_predictions")},
        "pixels": [int(n) for n in hist],
        "total_predictions": len(pred),
    }


def pool(rows):
    objects = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "censored_predictions", "total_predictions")}
    tn, fp, fn, tp = map(int, np.sum([r["pixels"] for r in rows], axis=0))
    require(tp + fn > 0 and objects["tp"] + objects["fn"] > 0, "no eligible validation instances")
    require(
        objects["tp"] + objects["fp"] + objects["censored_predictions"] == objects["total_predictions"],
        "prediction accounting",
    )
    metrics = dict(
        tent_iou=tp / (tp + fp + fn),
        tent_dice=2 * tp / (2 * tp + fp + fn),
        tent_recall=tp / (tp + fn),
        **object_metrics(objects),
    )
    return dict(metrics=metrics, objects=objects, pixels=dict(tp=tp, tn=tn, fp=fp, fn=fn))


def run(model, paths, info, hp, seal):
    from .linked import FIXED_EPOCH, FROZEN_STATE, SCOPE, validate_export, validate_scope
    from .reviewed import NIJMEGEN

    require(info.get("profile_sha256") == NIJMEGEN, "linked identity required")
    validate_scope(info, hp)
    winner = FIXED_EPOCH
    p = profile(hp, info.get("delivery_sha256"))
    require(info.get("linked_recipe") == p["recipe"], "recipe changed")
    hp = p["recipe"]
    require(
        hp["epochs"] == 1
        and hp["seed"] == 42
        and hp["learning_rate"] == 0.003
        and hp["batch_size"] == 1
        and hp["steps"] == 24,
        "fixed single-endpoint design",
    )
    require(not hasattr(model, "correction"), "already adapted")
    files = {q.name: q for q in paths}

    def rows(role):
        return [(n, materialize(files[n], p["chips"][n])) for n in info[role + "_chip_names"]]

    from importlib.metadata import version

    require(version("polymetrics") == "0.2.2", "scorer version")
    model.eval().requires_grad_(False)
    before = frozen_hash(model)
    require(before == FROZEN_STATE, "frozen state changed")
    train = rows("train")
    rows("excluded")
    train_map = [(item, features(model, item)) for _, item in train]
    model.add_residual()
    module = model.correction
    module.requires_grad_(True)
    initial = hashlib.sha256(
        b"".join(v.detach().contiguous().numpy().tobytes() for v in module.parameters())
    ).hexdigest()
    require(sum(x.numel() for x in model.parameters() if x.requires_grad) == 1873, "parameter scope")
    counts = Counter((item["site"], kind) for _, item in train for kind, _ in item["windows"])
    fit_weights = weights(train)
    opt = torch.optim.AdamW(module.parameters(), lr=0.003, weight_decay=0.0001, foreach=False)
    curve = []
    for _ in range(24):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for item, maps in train_map:
            z = module(*maps)
            term = loss(z, item, fit_weights)
            term.backward()
            total += float(term.detach())
        nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        curve.append(total)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        endpoint_loss = sum(float(loss(module(*maps), item, fit_weights)) for item, maps in train_map)
    require(frozen_hash(model) == before and all(torch.isfinite(v).all() for v in module.parameters()), "base drift")
    state = hashlib.sha256(b"".join(v.detach().contiguous().numpy().tobytes() for v in module.parameters())).hexdigest()
    # Finish endpoint verification and seal before any development imagery is opened.
    require(state != initial, "no actual parameter update")
    proof = seal(model, train[0][1]["rgb"], state)
    validate_export(state, proof)
    development = rows("val")
    balance = weights(development)
    scores = [[], []]
    detail = {}
    vals = [0.0, 0.0]
    with torch.no_grad():
        for name, item in development:
            x, a, b = features(model, item)
            pm = (a + b) * 0.5
            base = torch.stack((1 - pm, pm), 1).clamp_min(1e-30).log()
            for k, z in enumerate((base, module(x, a, b))):
                vals[k] += float(loss(z, item, balance))
                scores[k].append(stats(z.softmax(1)[0, 1].numpy(), item))
            detail[name] = dict(baseline=scores[0][-1], endpoint=scores[1][-1])
    base, endpoint = map(pool, scores)
    require(frozen_hash(model) == before, "immutable comparator changed")
    return dict(
        per_chip=detail,
        mode=SCOPE,
        provenance=stable(info),
        checkpoint=BASE,
        frozen_sha256=before,
        endpoint_sha256=state,
        updates=24,
        parameters=1873,
        curve=curve,
        train_loss=endpoint_loss,
        validation_loss=vals[1],
        base_loss=vals[0],
        baseline=base,
        endpoint=endpoint,
        selected_epoch=winner,
        selected=endpoint,
        scored_once=True,
        training_sites=len({site for site, _ in counts}),
        validation_sites=len({site for site, _ in balance}),
        unit_counts=[[s, k, v] for (s, k), v in sorted(counts.items())],
    )
