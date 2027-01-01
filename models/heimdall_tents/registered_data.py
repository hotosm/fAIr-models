"""Training on registered fAIr data with explicitly confirmed complete annotation coverage."""

import json
import random
import re

import mercantile
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import box, shape
from shapely.ops import unary_union

from fair.stac.splits import chip_tile, split_areas

from .ci_zeeburg import BOUNDS as ZEEBURG_BOUNDS
from .coverage_adapter import DEMO_BOUNDS, canonical, digest, label_file, roster
from .fair_data import label_features, read_chip
from .registry import BOUNDS as LINKED_BOUNDS


def _partition(tiles, ratio, seed):
    """Choose a cut using only coordinates. Leave an entire grid line between active sets."""
    if type(ratio) not in (float, int) or not 0 < ratio < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Invalid spatial split ratio or seed")
    axes = [(axis, direction) for axis in (0, 1) for direction in (1, -1)]
    random.Random(seed).shuffle(axes)
    best = None
    groups = None
    for axis, direction in axes:
        pos = {p.name: t[axis] * direction for t, p in tiles.items()}
        for cut in sorted(set(pos.values())):
            train = sorted(k for k, v in pos.items() if v < cut - 1)
            val = sorted(k for k, v in pos.items() if v >= cut)
            if not train:
                continue
            excluded = sorted(k for k, v in pos.items() if v == cut - 1)
            cost = (abs(len(val) / (len(train) + len(val)) - ratio), len(excluded))
            if best is None or cost < best:
                best = cost
                groups = dict(train=train, val=val, excluded=excluded, test=[])
    if groups is None:
        raise ValueError("No spatial cut with a full tile gap. Supply a larger area or separate sites.")
    info = {
        "strategy": "buffered_xyz",
        "description": "Coordinate-only spatial cut with a gap of at least one tile. No independent test split.",
        "seed": seed,
        "val_ratio": ratio,
        "active_val_ratio": len(groups["val"]) / (len(groups["train"]) + len(groups["val"])),
    }
    for key, names in groups.items():
        info[key + "_chip_names"] = names
        info[key + "_count"] = len(names)
    return info


def registered_split(paths, labels, hp):
    if hp.get("licensed_complete_grid") is not True or hp.get("ci_proposal_only") is not None:
        raise ValueError("Explicit full-grid confirmation required without legacy demonstration flags")
    if not paths or any(not re.fullmatch(r"OAM-\d+-\d+-\d+\.tiff?", p.name) for p in paths):
        raise ValueError("Expected OAM-x-y-z.tif chips")
    tiles = {chip_tile(p.name): p for p in paths}
    if len(tiles) != len(paths) or len({t.z for t in tiles}) != 1:
        raise ValueError("Expected distinct XYZ locations at one zoom")
    if max(t.x for t in tiles) - min(t.x for t in tiles) >= 2 ** (next(iter(tiles)).z - 1):
        raise ValueError("A wrapped or intercontinental grid needs a separate spatial review")
    info = _partition(tiles, hp.get("val_ratio", 0.2), hp.get("split_seed", 42))
    areas = {f["properties"]["ml-aoi:split"]: shape(f["geometry"]) for f in split_areas(info)["features"]}
    if not areas["train"].disjoint(areas["validate"]):
        raise ValueError("Training and validation footprints touch")
    domain = unary_union([box(*mercantile.bounds(t)) for t in tiles])
    if any(domain.intersection(box(*b)).area > 0 for b in (DEMO_BOUNDS, ZEEBURG_BOUNDS, LINKED_BOUNDS)):
        raise ValueError("The partial demonstration region requires its original coverage checks")

    source = label_file(labels)
    features = label_features(labels, licensed_complete_grid=True)
    domain = domain.buffer(1e-12)
    if not features:
        raise ValueError("No annotated tent polygons")
    ids = {}
    rows = json.loads(source.read_bytes())["features"]
    for (geometry, _), row in zip(features, rows, strict=True):
        geom = shape(geometry)
        if geom.is_empty or not geom.is_valid or geom.has_z or not domain.covers(geom):
            raise ValueError("Invalid or out-of-grid tent polygon")
        sides = {key for key, area in areas.items() if geom.intersection(area).area > 0}
        instance = row["properties"].get("instance_id")
        if instance is not None:
            if not isinstance(instance, str) or not instance.strip():
                raise ValueError("Invalid instance ID")
            sides = ids.setdefault(instance, set()).union(sides)
            ids[instance] = sides
        if len(sides) > 1:
            raise ValueError("One object crosses the training and validation split")

    pixels = {"train": set(), "val": set()}
    classes = {"train": set(), "val": set()}
    targets = {}
    for tile, path in tiles.items():
        with rasterio.open(path) as src:
            if src.crs is None or src.crs.to_epsg() not in (4326, 3857):
                raise ValueError("Expected EPSG:4326 or EPSG:3857 chips")
            bounds = mercantile.bounds(tile) if src.crs.to_epsg() == 4326 else mercantile.xy_bounds(tile)
            expected = from_bounds(bounds[0], bounds[1], bounds[2], bounds[3], 256, 256)
            if not np.allclose(src.transform, expected, atol=abs(expected.a) * 1e-6, rtol=0):
                raise ValueError("Raster transform does not match XYZ location")
        image, mask = read_chip(path, features)
        rgb = digest(image.tobytes())
        targets[path.name] = (rgb, digest(mask.tobytes()))
        if path.name in info["excluded_chip_names"]:
            continue
        role = "train" if path.name in info["train_chip_names"] else "val"
        if not np.any(mask != 255):
            raise ValueError("An active chip has no valid pixels")
        classes[role].update(np.unique(mask).tolist())
        pixels[role].add(rgb)
    if pixels["train"] & pixels["val"]:
        raise ValueError("Identical imagery across splits")
    if any(not {0, 1} <= values for values in classes.values()):
        raise ValueError("Training and validation each require tent and background pixels")
    info["input_sha256"] = digest(canonical([digest(source.read_bytes()), roster(paths), targets]))
    return info
