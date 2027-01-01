"""Verified, sparse local materialization for the native correction step."""

import hashlib
import json
from pathlib import Path

import mercantile
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import transform_geom
from shapely import to_wkb
from shapely.geometry import box, shape

from fair.stac.splits import chip_tile, split_areas

from .fair_data import read_chip
from .registry import BOUNDS, NIJMEGEN, REGISTRY, ROOT

BASE = "818860cb48affd2d31ab4340c7d4d41f492d40689f28372f9bd846517a34c35a"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def stable(x):
    return digest(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def filehash(p):
    require(not p.is_symlink() and p.is_file(), "plain file required")
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(g):
    obj = shape(g)
    require(obj.is_valid and obj.geom_type == "Polygon" and not obj.is_empty and not obj.has_z, "simple 2D polygon")
    return digest(to_wkb(obj.normalize(), byte_order=1, include_srid=False))


def registry():
    path = ROOT / "coverage-registry.json"
    require(filehash(path) == REGISTRY, "unrecognized registry")
    data = json.loads(path.read_bytes())
    from .ci_zeeburg import PIN

    require(data["zeeburg_coverage"] == PIN and data["nijmegen_profile"] == NIJMEGEN, "profile identity")
    require(filehash(ROOT / "finetune-example.json") == data["example_sha256"], "linked STAC mismatch")
    return data


def matches(paths):
    # Reject partial edits to either the roster or labels inside the linked area.
    domain = box(*BOUNDS)
    for path in paths:
        try:
            tile = chip_tile(path.name)
        except ValueError:
            continue
        if domain.intersection(box(*mercantile.bounds(tile))).area > 0:
            return True
    return False


# A separate reproduction, never a replacement for the historical evaluation.
DELIVERY_150 = "572c132fac541ac36bf3846808afd67b0512c586e3049907addc7f8ed052c9ad"


def profile(hp, delivery=None):
    registry()
    path = ROOT / "finetune-profile.json"
    require(filehash(path) == NIJMEGEN, "unrecognized linked profile")
    p = json.loads(path.read_bytes())
    require(p["base"] == BASE and p["algorithm"] == "native-v1", "base or recipe")
    for name, expected in p["files"].items():
        require(filehash(ROOT / name) == expected, "linked layer mismatch")
    expected_hp = dict(
        licensed_complete_grid=False,
        base_checkpoint_sha256=BASE,
        coverage_sha256=REGISTRY,
        epochs=1,
        batch_size=1,
        learning_rate=0.0001,
        val_ratio=0.2,
        split_seed=42,
    )
    require(stable(hp) == stable(expected_hp), "linked profile requires exact stock defaults")
    if delivery is not None:
        require(delivery == DELIVERY_150, "unknown linked delivery")
        variants = ROOT / "finetune-delivery-150.json"
        require(filehash(variants) == delivery, "delivery manifest drift")
        pins = json.loads(variants.read_bytes())
        require(set(pins) == set(p["chips"]), "delivery roster drift")
        for name, pair in pins.items():
            require(set(pair) == {"file", "rgb"}, "only JPEG bytes and decoded RGB may differ")
            p["chips"][name].update(pair)
    return p


def plan(paths, labels, hp):
    p = profile(hp)
    files = {path.name: filehash(path) for path in paths}
    require(len(paths) == len(files) and set(files) == set(p["chips"]), "exact delivered roster")
    delivery = None
    if any(files[name] != row["file"] for name, row in p["chips"].items()):
        delivery = DELIVERY_150
        p = profile(hp, delivery)
    for path in paths:
        row = p["chips"][path.name]
        require(
            files[path.name] == row["file"] and filehash(Path(str(path) + ".aux.xml")) == row["aux"],
            "unverified stock JPEG delivery",
        )
    result = inspect_plan(paths, labels, hp, p)
    if delivery is not None:
        result["delivery_sha256"] = delivery
    result.update(coverage_registry=REGISTRY, linked_recipe=p["recipe"])
    return result


def inspect_plan(paths, labels, hp, p):
    catalog = p["chips"]
    buffered = p.get("buffered_split")
    if buffered is not None:
        from .registered_data import _partition

        layout = {chip_tile(path.name): path for path in paths}
        require(
            "training_binding" not in p
            and len({t.z for t in layout}) == 1
            and len({row["site"] for row in catalog.values()}) == 1,
            "linked single-area scope",
        )
        require(_partition(layout, hp["val_ratio"], hp["split_seed"]) == buffered, "coordinate split drift")
    require(
        bool(catalog) and len(paths) == len(catalog) and {x.name for x in paths} == set(catalog),
        "exact delivered roster",
    )
    require("training_binding" not in p, "linked roster only")
    require(not labels.is_symlink(), "labels link")
    if labels.is_dir():
        require([q.name for q in labels.iterdir()] == ["labels.geojson"], "one adapted file")
        labels = labels / "labels.geojson"
    require(not labels.is_symlink(), "labels link")
    fc = json.loads(labels.read_bytes())
    require(fc["type"] == "FeatureCollection" and set(fc) == {"type", "features"}, "adapted GeoJSON")
    delivered = {}
    for f in fc["features"]:
        props = f["properties"]
        require(
            f["type"] == "Feature" and props == {"class": "tent", "label": 1} and type(props["label"]) is int,
            "stock adapted class",
        )
        k = key(f["geometry"])
        require(k not in delivered, "duplicate adapted geometry")
        delivered[k] = f["geometry"]
    seen = set()
    ids = set()
    sites = {}
    tile_roles = {}
    counts = {"train": 0, "val": 0}
    train_negative = False
    splits = {
        "strategy": "whole_site",
        "description": "Disjoint reviewed sites with fixed assignments. No independent test.",
        "seed": 42,
    }
    for role in ("train", "val", "excluded", "test"):
        names = sorted(n for n, row in catalog.items() if row["role"] == role)
        splits[role + "_chip_names"] = names
        splits[role + "_count"] = len(names)
    for name, row in catalog.items():
        tile = chip_tile(name)
        role = row["role"]
        require(
            tile not in tile_roles
            and role in {"train", "val", "excluded"}
            and name == f"OAM-{tile.x}-{tile.y}-{tile.z}.tif",
            "XYZ identity",
        )
        tile_roles[tile] = role

        if role == "excluded":
            require(not row["windows"], "excluded support")
            continue
        require(row["site"] and row["source"] and row["review"] and row["license"], "missing provenance")
        require(
            row["site"] == "Nijmegen" and row["exposure"] == ("fit" if role == "train" else "spent-development"),
            "unregistered site or role",
        )
        require(row["rgb"] not in seen, "identical chip")
        seen.add(row["rgb"])
        if buffered is None:
            require(sites.setdefault(row["site"], role) == role, "site leakage")
        domain = box(*mercantile.bounds(tile))
        for w in row["windows"]:
            require(
                w["id"] not in ids and w["id"],
                "window identity",
            )
            ids.add(w["id"])
            if w["kind"] in ("tent", "fabric"):
                require(w["kind"] == "tent" or role == "train", "partial fabric cannot validate")
                geom = delivered.pop(key(w["geometry"]), None)
                require(geom is not None and domain.contains(shape(geom)), "missing or incomplete tent")
                counts[role] += int(w["kind"] == "tent")
            else:
                require(w["kind"] in ("negative", "confuser") and w["category"], "reviewed negative")
                train_negative |= role == "train"
    require(not delivered and all(counts.values()), "no eligible positive or unmatched labels")
    require(train_negative, "missing training negative supervision")
    for a, ra in tile_roles.items():
        for z, rz in tile_roles.items():
            if a == z:
                continue
            pa = box(*mercantile.bounds(a))
            pz = box(*mercantile.bounds(z))
            require(pa.intersection(pz).area == 0, "overlapping XYZ footprints")
            if {ra, rz} == {"train", "val"}:
                require(not pa.intersects(pz), "neighbor leakage")
    if buffered is not None:
        for group in ("train", "val", "excluded", "test"):
            require(splits[group + "_chip_names"] == buffered[group + "_chip_names"], "buffer assignment")
        splits.update(buffered)
    split_areas(splits)
    splits.update(
        profile_sha256=NIJMEGEN,
        base_sha256=BASE,
        adapted_sha256=filehash(labels),
        complete_instances=counts,
    )
    return splits


def materialize(path, row):
    require(filehash(path) == row["file"], "chip byte drift")
    aux = Path(str(path) + ".aux.xml")
    require((filehash(aux) if aux.exists() else None) == row["aux"], "auxiliary metadata drift")
    t = chip_tile(path.name)
    with rasterio.open(path) as src:
        epsg = src.crs.to_epsg() if src.crs else None
        require(epsg == row.get("epsg", 4326) and epsg in (3857, 4326), "native CRS")
        bounds = mercantile.bounds(t) if epsg == 4326 else mercantile.xy_bounds(t)
        grid = from_bounds(bounds[0], bounds[1], bounds[2], bounds[3], 256, 256)
        require(
            src.shape == (256, 256)
            and np.allclose(src.transform, grid, rtol=0, atol=abs(grid.a) * 1e-6)
            and list(src.transform)[:6] == row["affine"]
            and src.driver == row["driver"],
            "native grid",
        )
        valid = src.dataset_mask() > 0
        grid = src.transform
    if row.get("encoding") == "explicit-ignore":
        return explicit(path, row, grid, epsg)
    require(epsg == 4326, "rectangular WGS84 profile")
    rgb, _ = read_chip(path, [])
    require(digest(rgb.tobytes()) == row["rgb"], "decoder drift")
    y = np.full((256, 256), 255, dtype=np.uint8)
    truth = []
    windows = []
    for w in row["windows"]:
        x0, y0, x1, y1 = w["box"]
        require(
            all(type(c) is int for c in w["box"]) and 0 <= x0 < x1 <= 256 and 0 <= y0 < y1 <= 256, "half-open window"
        )
        area = np.s_[y0:y1, x0:x1]
        require((y[area] == 255).all() and valid[area].all(), "overlap or invalid support")
        y[area] = 0
        if w["kind"] == "tent":
            g = shape(w["geometry"])
            support = box(*(grid * (x0, y1)), *(grid * (x1, y0)))
            require(support.contains(g) and support.boundary.disjoint(g), "clipped truth")
            a = rasterize([(g, 1)], out_shape=y.shape, transform=grid, dtype="uint8")
            require(a.sum() == a[area].sum() and 0 < a.sum() < y[area].size, "truth raster")
            y[area] = a[area]
            truth.append(g)
        windows.append((w["kind"], area))
    require(digest(y.tobytes()) == row["mask"], "mask drift")
    require(bool(windows) == (row["role"] != "excluded"), "active or excluded coverage")
    return dict(rgb=rgb, y=y, truth=truth, grid=grid, windows=windows, site=row["site"])


def explicit(path, row, grid, epsg):
    """Use supplied semantic supports and distinct vectors, never connected components."""
    positive = [w for w in row["windows"] if w["kind"] in ("tent", "fabric")]
    require(bool(row["ignore"]), "explicit ignore missing")
    features = [(w["geometry"], 1) for w in positive] + [(g, 255) for g in row["ignore"]]
    rgb, y = read_chip(path, features)
    require(digest(rgb.tobytes()) == row["rgb"] and digest(y.tobytes()) == row["mask"], "semantic binding")
    if "supports" in row:
        from .grouped import assign

        require(epsg == 4326, "support CRS")
        return assign(row, grid, rgb, y)
    return assign_units(row, grid, epsg, rgb, y)


def assign_units(row, grid, epsg, rgb, y):
    from scipy.ndimage import binary_dilation

    used = np.zeros(y.shape, dtype=bool)
    truth = []
    units = []
    assignments = []
    for w in sorted(row["windows"], key=lambda x: x["id"]):
        g = w["geometry"]
        hit = rasterize([(transform_geom(4326, epsg, g), 1)], transform=grid, out_shape=y.shape, dtype="uint8") == 1
        is_positive = w["kind"] in ("tent", "fabric")
        require(
            hit.any()
            and int(hit.sum()) == w["pixels"]
            and not (hit & used).any()
            and (y[hit] == int(is_positive)).all(),
            "review region mismatch",
        )
        used |= hit
        if w["kind"] == "tent":
            require(
                not hit[[0, -1]].any()
                and not hit[:, [0, -1]].any()
                and not (binary_dilation(hit, np.ones((3, 3))) & (y == 255)).any(),
                "clipped full instance",
            )
            truth.append(shape(g))
            assignments.append(len(units))
        units.append([w["kind"], hit])
    require(not ((y == 1) & ~used).any(), "unassigned foreground")
    # Assign only already reviewed zero pixels in the declared two-pixel context.
    for _ in range(row["band"]):
        for j in assignments:
            extra = binary_dilation(units[j][1], np.ones((3, 3))) & (y == 0) & ~used
            units[j][1] |= extra
            used |= extra
    require(np.array_equal(used, y != 255), "unassigned known support")
    return dict(rgb=rgb, y=y, truth=truth, grid=grid, epsg=epsg, windows=units, site=row["site"])
