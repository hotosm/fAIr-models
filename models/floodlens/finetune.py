"""Fine-tune FloodLens from georeferenced RGB chips and reviewed GeoJSON polygons."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize

from .predict import MEAN, STD


def _polygons(path, field, allowed, crs):
    import geopandas as gpd

    data = gpd.read_file(path)
    if data.empty or data.crs is None or field not in data or not data[field].isin(allowed).all():
        raise ValueError(f"{path}: expected georeferenced polygons with {field} in {allowed}")
    data = data.to_crs(crs)
    if not (data.geom_type.isin(["Polygon", "MultiPolygon"]) & data.is_valid & ~data.is_empty).all():
        raise ValueError(f"{path}: repair empty or invalid polygons")
    return data


def _footprints(folder):
    import geopandas as gpd
    from shapely.geometry import box

    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".tif", ".tiff"})
    if not paths:
        raise ValueError("No GeoTIFF chips found")
    boxes = []
    crs = None
    for path in paths:
        with rasterio.open(path) as src:
            crs = crs or src.crs
            if (src.count, *src.shape) != (3, 256, 256) or set(src.dtypes) != {"uint8"}:
                raise ValueError(f"{path}: expected a 256 x 256 uint8 RGB chip")
            tr = src.transform
            if not crs or src.crs != crs or tr.b or tr.d or tr.a <= 0 or tr.e >= 0:
                raise ValueError(f"{path}: use north-up chips in one CRS")
            boxes.append(box(*src.bounds))
    tiles = gpd.GeoDataFrame({"path": paths}, geometry=boxes, crs=crs)
    for i, geom in enumerate(boxes):
        for j in tiles.sindex.query(geom):
            if j < i and geom.intersection(boxes[j]).area > min(geom.area, boxes[j].area) * 1e-9:
                raise ValueError(f"Overlapping chip footprints: {paths[i]} and {paths[j]}")
    return tiles


def _assign(tiles, regions):
    if regions:
        areas = _polygons(regions, "split", ["train", "validation", "test"], tiles.crs).dissolve(by="split")
        if not {"train", "validation"} <= set(areas.index):
            raise ValueError("Regions require train and validation")
        for key, area in areas.geometry.items():
            for other, b in areas.geometry.items():
                if key < other and area.intersection(b).area > 0:
                    raise ValueError("Split regions overlap")
        tiles["split"] = None
        for key, area in areas.geometry.items():
            for i, geom in tiles.geometry.items():
                if geom.difference(area).area <= geom.area * 1e-8:
                    tiles.at[i, "split"] = key
        return [s for s in ("train", "validation", "test") if s in areas.index]

    # Reserve the easternmost fifth of columns, or the northernmost rows on a vertical strip.
    bounds = tiles.bounds
    for start, end in [("minx", "maxx"), ("miny", "maxy")]:
        width = (bounds[end] - bounds[start]).median()
        indices = np.rint((bounds[start] - bounds[start].min()) / width).astype(int)
        columns = sorted(indices.unique())
        if len(columns) >= 2:
            cut = columns[-max(1, round(len(columns) / 5))]
            tiles["split"] = np.where(indices >= cut, "validation", "train")
            return ["train", "validation"]
    raise ValueError("Need two or more spatial groups")


def prepare(images, labels, regions=None):
    tiles = _footprints(images)
    keys = _assign(tiles, regions)
    data = _polygons(labels, "class", ["non-water", "water"], tiles.crs)
    owners = [set() for _ in range(len(data))]
    matches = {}
    for i, row in tiles.dropna(subset=["split"]).iterrows():
        geom = row.geometry
        matches[i] = []
        for j in sorted(data.sindex.query(geom)):
            if geom.intersection(data.geometry.iloc[j]).area > geom.area * 1e-10:
                owners[j].add(row["split"])
                matches[i].append(j)
    excluded = [j for j, s in enumerate(owners) if len(s) > 1]
    groups = {key: [] for key in keys}
    counts = {key: [0, 0] for key in keys}
    tiles["used"] = False
    for i, ids in matches.items():
        row = tiles.loc[i]
        subset = data.iloc[[j for j in ids if len(owners[j]) == 1]]
        if subset.empty:
            continue
        with rasterio.open(row.path) as src:
            target = np.full(src.shape, 255, dtype=np.uint8)
            valid = (src.read_masks() > 0).all(axis=0)
            for code, name in enumerate(("non-water", "water")):
                geoms = subset.geometry[subset["class"] == name]
                if geoms.empty:
                    continue
                mask = (
                    rasterize(
                        [(g, 1) for g in geoms],
                        out_shape=src.shape,
                        transform=src.transform,
                        dtype="uint8",
                    ).astype(bool)
                    & valid
                )
                if (mask & (target != 255)).any():
                    raise ValueError(f"Conflicting reviewed labels in {row.path.name}")
                target[mask] = code
                counts[row["split"]][code] += int(mask.sum())
            if (target != 255).any():
                groups[row["split"]].append((row.path, target))
                tiles.at[i, "used"] = True
    for key, tally in counts.items():
        if not all(tally):
            raise ValueError(f"{key} needs both classes after filtering. Counts {tally}. Adjust regions or labels.")
    tiles["path"] = [p.name for p in tiles.path]
    report = {
        "chips": {k: len(v) for k, v in groups.items()},
        "pixels_nonwater_water": counts,
        "excluded_crossing_features_zero_based": excluded,
        "unused_chips": int((~tiles.used).sum()),
    }
    return groups, report, tiles.to_json(to_wgs84=True, drop_id=True)


class Chips:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, target = self.rows[i]
        with rasterio.open(path) as src:
            rgb = src.read()
        return (rgb.astype(np.float32) / 255 - MEAN) / STD, target.astype(np.int64)


def loss(z, y):
    import torch

    z = z.float()
    ce = torch.nn.functional.cross_entropy(z, y, ignore_index=255)
    v = y != 255
    p = z.softmax(1)[:, 1][v]
    t = (y[v] == 1).float()
    d1 = (2 * (p * t).sum() + 1) / ((p + t).sum() + 1)
    d0 = (2 * ((1 - p) * (1 - t)).sum() + 1) / ((2 - p - t).sum() + 1)
    return 0.5 * ce + 0.5 * (1 - (d1 + d0) / 2)


def evaluate(m, loader, device):
    import torch

    m.eval()
    c = torch.zeros(4, dtype=torch.long, device=device)
    with torch.inference_mode():
        for x, y in loader:
            y = y.to(device)
            z = m(x.to(device))
            v = y != 255
            c += torch.bincount((2 * y[v] + z.argmax(1)[v]), minlength=4)
    tn, fp, fn, tp = c.tolist()

    def d(a, b):
        return a / b if b else None

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "water_iou": d(tp, tp + fp + fn),
        "water_f1": d(2 * tp, 2 * tp + fp + fn),
        "precision": d(tp, tp + fp),
        "recall": d(tp, tp + fn),
        "nonwater_iou": d(tn, tn + fp + fn),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["images", "labels", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--regions", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--backbone", choices=["frozen", "full"], default="frozen")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if not a.prepare_only and (not a.weights or not a.weights.is_file()):
        p.error("Provide --weights or use --prepare-only")
    if a.epochs < 1 or a.batch_size < 1 or not np.isfinite(a.lr) or a.lr <= 0:
        p.error("Epochs, batch size and learning rate must be positive")
    if a.out.exists():
        p.error("Choose a new output directory")
    groups, summary, split_geojson = prepare(a.images, a.labels, a.regions)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "split.geojson").write_text(split_geojson)
    (a.out / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)
    if a.prepare_only:
        return
    import segmentation_models_pytorch as smp
    import torch
    from torch.utils.data import DataLoader

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=2).to(device)
    model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True), strict=True)
    enc = {id(p) for p in model.encoder.parameters()}
    for p in model.encoder.parameters():
        p.requires_grad_(a.backbone == "full")
    param_groups = [{"params": [p for p in model.parameters() if id(p) not in enc], "lr": a.lr}]
    if a.backbone == "full":
        param_groups.append({"params": list(model.encoder.parameters()), "lr": a.lr / 10})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    train, val, *test = [
        DataLoader(Chips(r), batch_size=a.batch_size, shuffle=i == 0, num_workers=0)
        for i, r in enumerate(groups.values())
    ]
    baseline = evaluate(model, val, device)
    best = baseline["water_iou"]
    if best is None:
        raise ValueError("Validation requires water annotations")

    def state():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    weights = state()
    best_epoch = 0
    history = []
    for e in range(a.epochs):
        model.train()
        if a.backbone == "frozen":
            model.encoder.eval()
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eval()
        total = 0.0
        for x, y in train:
            optimizer.zero_grad(set_to_none=True)
            batch_loss = loss(model(x.to(device)), y.to(device))
            if not torch.isfinite(batch_loss):
                raise RuntimeError("Nonfinite loss")
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(batch_loss.item())
        metrics = evaluate(model, val, device)
        history.append({"epoch": e + 1, "train_loss": total / len(train), "validation": metrics})
        if metrics["water_iou"] is not None and metrics["water_iou"] > best:
            best = metrics["water_iou"]
            weights = state()
            best_epoch = e + 1
        print(history[-1], flush=True)
    model.load_state_dict(weights)
    torch.save(weights, a.out / "fine_tuned.pth")
    report = {
        "backbone": a.backbone,
        "best_epoch": best_epoch,
        "baseline_validation": baseline,
        "best_validation": evaluate(model, val, device),
        "history": history,
    }
    if test:
        report["fine_tuned_test"] = evaluate(model, test[0], device)
        model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True))
        report["baseline_test"] = evaluate(model, test[0], device)
    (a.out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
