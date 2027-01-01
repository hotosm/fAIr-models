"""Split the demonstration by tile column before reading labels."""

import mercantile
import numpy as np
import rasterio
from shapely.geometry import box, shape
from shapely.ops import unary_union

from fair.stac.splits import chip_tile, split_areas

from .fair_data import label_features, read_chip


def require(value, message):
    if not value:
        raise ValueError(message)


def smoke(paths, labels, hp):
    require(hp == dict(val_ratio=0.2, split_seed=42), "Fixed CI parameters required")
    tiles = {chip_tile(p.name): p for p in paths}
    x0 = min(t.x for t in tiles)
    y0 = min(t.y for t in tiles)
    require(
        len(paths) == len(tiles) == 25
        and set(tiles) == {(x, y, 20) for x in range(x0, x0 + 5) for y in range(y0, y0 + 5)},
        "Expected a contiguous 5 by 5 grid at zoom 20",
    )
    fs = label_features(labels)
    groups = {"train": [], "val": [], "excluded": []}
    classes = {k: set() for k in groups}
    for t, p in sorted(tiles.items()):
        with rasterio.open(p) as ds:
            require(
                ds.crs.to_epsg() == 4326
                and ds.shape == (256, 256)
                and np.allclose(ds.bounds, mercantile.bounds(t), atol=1e-12, rtol=0),
                "XYZ registration failed",
            )
        role = ("train", "train", "train", "excluded", "val")[t.x - x0]
        groups[role].append(p.name)
        if role != "excluded":
            _, mask = read_chip(p, fs)
            classes[role].update(np.unique(mask).tolist())
    for role in ("train", "val"):
        require(classes[role] == {0, 1, 255}, "Missing proposal class or ignore support")
    info = dict(
        strategy="proposal_buffered_columns",
        description="CI only. West three columns train, fourth excluded, fifth validation. No independent test.",
        seed=42,
        val_ratio=0.2,
        active_val_ratio=0.25,
        test_count=0,
        test_chip_names=[],
    )
    for k, names in groups.items():
        info[k + "_chip_names"] = names
        info[k + "_count"] = len(names)
    areas = split_areas(info)
    a, b = [shape(f["geometry"]) for f in areas["features"]]
    guard = unary_union([box(*mercantile.bounds(chip_tile(n))) for n in groups["excluded"]])
    require(
        a.disjoint(b)
        and abs(a.distance(b) - 360 / 2**20) < 1e-12
        and all(guard.intersection(g).area == 0 for g in [a, b]),
        "Buffer failure",
    )
    import json

    info["split_areas"] = json.loads(
        json.dumps({k: f["geometry"] for k, f in zip(("train", "val"), areas["features"], strict=True)})
    )
    require(split_areas(info) == areas, "Area mismatch")
    return info
