"""Read fAIr RGB chips and tent polygons into three-state training masks."""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any

import numpy as np

from .model.core import IGNORE_INDEX, TENT, validate_mask


def plan_split(
    chip_names: list[str],
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
    assignments: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Use frozen site assignments or disconnected XYZ components; never random chips."""
    if len(chip_names) < 2 or len(set(chip_names)) != len(chip_names):
        raise ValueError("At least two distinct chip names are required")
    if not math.isfinite(val_ratio) or not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between zero and one")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if assignments is not None:
        if set(assignments) != set(chip_names):
            raise ValueError("Frozen split assignments must cover every chip exactly once")
        group_splits: dict[str, str] = {}
        site_splits: dict[str, str] = {}
        names = {split: [] for split in ("train", "val", "test")}
        for chip in sorted(chip_names):
            row = assignments[chip]
            split, site, group = (row.get(key) for key in ("split", "site_id", "leakage_group"))
            if split not in names or not site or not group:
                raise ValueError("Each frozen assignment needs a split, site and leakage group")
            if group in group_splits and group_splits[group] != split:
                raise ValueError("Leakage group crosses frozen splits")
            if site in site_splits and site_splits[site] != split:
                raise ValueError("Site crosses frozen splits")
            group_splits[group] = site_splits[site] = split
            names[split].append(chip)
        if not names["train"] or not names["val"]:
            raise ValueError("Frozen assignments need train and validation chips")
        strategy = "frozen_site_group"
    else:
        # Keep every touching tile in a single connected component. A lone
        # connected area needs explicit reviewed spatial assignments, not a shuffle.
        tiles = {}
        zooms = set()
        for name in chip_names:
            match = re.fullmatch(r"OAM-(\d+)-(\d+)-(\d+)\.tiff?", name)
            if match is None:
                raise ValueError("Spatial split requires XYZ chip names or frozen site assignments")
            x, y, zoom = map(int, match.groups())
            if not 0 <= zoom <= 30 or not (0 <= x < 2**zoom and 0 <= y < 2**zoom):
                raise ValueError("Invalid XYZ tile coordinate")
            tiles[(x, y)] = name
            zooms.add(zoom)
        if len(zooms) != 1 or len(tiles) != len(chip_names):
            raise ValueError("Generic spatial split needs distinct tiles at one zoom")
        remaining = set(tiles)
        groups = []
        while remaining:
            first = min(remaining)
            remaining.remove(first)
            queue = [first]
            group = []
            while queue:
                x, y = queue.pop()
                group.append(tiles[(x, y)])
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        adjacent = (x + dx, y + dy)
                        if adjacent in remaining:
                            remaining.remove(adjacent)
                            queue.append(adjacent)
            groups.append(sorted(group))
        if len(groups) < 2:
            raise ValueError("No geographically separated tile components; supply reviewed split assignments")
        random.Random(seed).shuffle(groups)
        val = []
        target = max(1, math.ceil(val_ratio * len(chip_names)))
        while len(groups) > 1 and len(val) < target:
            val.extend(groups.pop())
        names = {"train": sorted(name for group in groups for name in group), "val": sorted(val), "test": []}
        strategy = "disconnected_xyz_components_no_event_metadata"

    return {
        "strategy": strategy,
        "train_chip_names": names["train"],
        "val_chip_names": names["val"],
        "test_chip_names": names["test"],
        "train_count": len(names["train"]),
        "val_count": len(names["val"]),
        "test_count": len(names["test"]),
        "seed": seed,
    }


def label_features(label_path: Path, *, licensed_complete_grid: bool = False) -> list[tuple[dict[str, Any], int]]:
    """Read WGS84 tent and explicit ignore polygons from a GeoJSON file."""
    root = Path(label_path)
    if root.is_dir():
        files = sorted(root.rglob("*.geojson"))
        if len(files) != 1:
            raise ValueError("Expected one GeoJSON label file")
        root = files[0]
    document = json.loads(root.read_text())
    if document.get("type") != "FeatureCollection":
        raise ValueError("Labels must be a GeoJSON FeatureCollection")
    crs = document.get("crs")
    if crs is not None and crs != {"type": "name", "properties": {"name": "EPSG:4326"}}:
        raise ValueError("Labels must use WGS84 coordinates")
    if licensed_complete_grid and ("coverage_v1" in document or document.get("partial")):
        raise ValueError("Partial annotations cannot be treated as complete")
    features = []
    for feature in document.get("features", []):
        properties = feature.get("properties") or {}
        value = properties.get("label")
        if licensed_complete_grid:
            if feature.get("type") != "Feature" or type(value) is not int or value != TENT:
                raise ValueError("Expected fAIr-adapted integer tent labels")
            if (
                "coverage_v1" in properties
                or properties.get("partial")
                or properties.get("ignore")
                or properties.get("human_verified") is False
                or properties.get("status") == "conditional AI proposal, material unconfirmed"
            ):
                raise ValueError("Partial annotations cannot be treated as complete")
        if (value == "tent" and type(properties.get("class")) is int and properties["class"] == TENT) or (
            value is None
            and type(properties.get("class")) is int
            and properties["class"] == TENT
            and properties.get("class_name") == "tent"
        ):
            value = TENT
        if isinstance(value, bool) or value not in (TENT, IGNORE_INDEX):
            raise ValueError("Every label must be tent=1 or ignore=255")
        geometry = feature.get("geometry")
        if not isinstance(geometry, dict) or geometry.get("type") not in ("Polygon", "MultiPolygon"):
            raise ValueError("Tent labels must be polygon geometries")
        features.append((geometry, int(value)))
    if licensed_complete_grid:
        return features
    from .coverage_adapter import bind

    return bind(features, label_path)


def read_chip(
    chip_path: Path,
    features: list[tuple[dict[str, Any], int]],
    *,
    exact_mask_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read RGB and labels; use exact reviewed pixels when a mask is supplied."""
    import rasterio
    from affine import Affine
    from rasterio.enums import ColorInterp
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom

    from .coverage_adapter import Features

    with rasterio.open(chip_path) as source:
        if source.count != 3 or source.width != 256 or source.height != 256:
            raise ValueError("Expected a 256x256 three-band GeoTIFF")
        if any(dtype != "uint8" for dtype in source.dtypes):
            raise ValueError("Expected uint8 RGB bands")
        if source.crs is None or source.transform.is_identity or source.transform.determinant == 0:
            raise ValueError("Expected a georeferenced RGB chip")
        if not np.isfinite(tuple(source.transform)[:6]).all():
            raise ValueError("Chip transform must be finite")
        colors = tuple(source.colorinterp)
        rgb = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        if set(colors) == set(rgb):
            indexes = [colors.index(color) + 1 for color in rgb]
        elif colors in {
            (ColorInterp.undefined,) * 3,
            (ColorInterp.gray, ColorInterp.undefined, ColorInterp.undefined),
        }:
            indexes = [1, 2, 3]
        else:
            raise ValueError("Chip bands have ambiguous RGB interpretation")
        image = np.moveaxis(source.read(indexes), 0, -1)
        if exact_mask_path is not None:
            with rasterio.open(exact_mask_path) as label_source:
                if (
                    label_source.driver != "GTiff"
                    or label_source.count != 1
                    or label_source.dtypes != ("uint8",)
                    or label_source.shape != source.shape
                    or label_source.crs != source.crs
                    or not np.allclose(tuple(label_source.transform), tuple(source.transform), rtol=0, atol=1e-8)
                ):
                    raise ValueError("Exact reviewed mask grid differs from RGB chip")
                mask = label_source.read(1)
            if np.any((mask != IGNORE_INDEX) & (source.dataset_mask() == 0)):
                raise ValueError("Exact reviewed mask supervises invalid source pixels")
        else:
            if isinstance(features, Features) and features.zeeburg:
                transformed = features.zeeburg_pixel_shapes(chip_path)
                grid = Affine.identity()
            else:
                transformed = [
                    (transform_geom("EPSG:4326", source.crs, geometry), value) for geometry, value in features
                ]
                grid = source.transform
            tents = rasterize(
                [(geometry, 1) for geometry, value in transformed if value == TENT],
                out_shape=(256, 256),
                transform=grid,
                dtype="uint8",
            )
            ignored = rasterize(
                [(geometry, 1) for geometry, value in transformed if value == IGNORE_INDEX],
                out_shape=(256, 256),
                transform=grid,
                dtype="uint8",
            )
            mask = tents.astype(np.uint8)
            mask[(ignored != 0) | (source.dataset_mask() == 0)] = IGNORE_INDEX
        if hasattr(features, "apply") and exact_mask_path is not None:
            raise ValueError("Coverage-only profile")
        if hasattr(features, "apply"):
            if not isinstance(features, Features):
                raise ValueError("Invalid coverage handler")
            features.apply(source, chip_path, mask)
    return image, validate_mask(mask, image.shape[:2])
