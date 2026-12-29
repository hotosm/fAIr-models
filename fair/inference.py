"""Offline inference over large areas, one block of tiles at a time."""

from __future__ import annotations

import logging
import math
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mercantile

from fair.utils.data import resolve_directory

logger = logging.getLogger(__name__)

# A tile's GeoTIFF and its sidecars (`OAM-x-y-z.tif.aux.xml`) share this prefix.
_TILE_FILE = re.compile(r"^OAM-(\d+)-(\d+)-(\d+)\.tiff?(\..+)?$")
_LINES = frozenset({"LineString", "MultiLineString"})


def predict_in_blocks(
    predict: Callable[..., dict[str, Any]],
    session: Any,
    input_images: dict[str, str],
    params: dict[str, Any],
    block_size: int = 16,
    stride: int = 14,
) -> dict[str, Any]:
    """Run `predict` per overlapping block of OAM-x-y-z tiles and merge the features, or once when no input has such
    tiles; objects wider than the overlap (`block_size - stride` tiles) can be cut at a block edge."""
    if not 1 <= stride <= block_size:
        raise ValueError(f"stride must be between 1 and block_size ({block_size}), got {stride}")
    tiles = {name: _tiles(resolve_directory(href)) for name, href in input_images.items()}
    key_sets = {name: set(by_key) for name, by_key in tiles.items()}
    if not any(key_sets.values()):
        return predict(session, input_images, params)
    keys = next(iter(key_sets.values()))
    if any(other != keys for other in key_sets.values()):
        raise ValueError(f"Inputs {sorted(input_images)} must cover the same tiles")
    zooms = {z for _, _, z in keys}
    if len(zooms) > 1:
        raise ValueError(f"Tiles must share one zoom, got {sorted(zooms)}")
    zoom = zooms.pop()
    x0, y0 = min(x for x, _, _ in keys), min(y for _, y, _ in keys)
    columns = _block_count(max(x for x, _, _ in keys) - x0 + 1, block_size, stride)
    rows = _block_count(max(y for _, y, _ in keys) - y0 + 1, block_size, stride)
    if columns == rows == 1:
        return predict(session, input_images, params)

    margin = (block_size - stride) // 2
    features: list[dict[str, Any]] = []
    first = True
    for row in range(rows):
        for column in range(columns):
            bx, by = x0 + column * stride, y0 + row * stride
            core = (
                -math.inf if column == 0 else bx + margin,
                -math.inf if row == 0 else by + margin,
                math.inf if column == columns - 1 else bx + margin + stride,
                math.inf if row == rows - 1 else by + margin + stride,
            )
            block = [k for k in keys if bx <= k[0] < bx + block_size and by <= k[1] < by + block_size]
            if not any(core[0] <= x < core[2] and core[1] <= y < core[3] for x, y, _ in block):
                continue
            with tempfile.TemporaryDirectory(prefix="fair-block-") as tmp:
                dirs = {name: _link(by_key, block, Path(tmp) / name) for name, by_key in tiles.items()}
                result = predict(session, dirs, params)
            kept = _in_core(result.get("features", []), core, zoom, keep_unplaced=first)
            first = False
            logger.info("block %d,%d of %dx%d: %d features", column, row, columns, rows, len(kept))
            features.extend(kept)
    return {"type": "FeatureCollection", "features": features}


def _tiles(directory: Path) -> dict[tuple[int, int, int], list[Path]]:
    by_key: dict[tuple[int, int, int], list[Path]] = {}
    for path in directory.rglob("OAM-*"):
        if path.is_file() and (match := _TILE_FILE.match(path.name)):
            by_key.setdefault((int(match[1]), int(match[2]), int(match[3])), []).append(path)
    return {key: paths for key, paths in by_key.items() if any(p.suffix in (".tif", ".tiff") for p in paths)}


def _block_count(extent: int, block_size: int, stride: int) -> int:
    return 1 + math.ceil(max(0, extent - block_size) / stride)


def _link(by_key: dict[tuple[int, int, int], list[Path]], block: list[tuple[int, int, int]], target: Path) -> str:
    target.mkdir(parents=True)
    for key in block:
        for path in by_key[key]:
            (target / path.name).symlink_to(path.resolve())
    return str(target)


def _in_core(
    features: list[dict[str, Any]], core: tuple[float, float, float, float], zoom: int, keep_unplaced: bool
) -> list[dict[str, Any]]:
    import shapely
    from shapely.geometry import MultiLineString, box, mapping, shape

    x_min, y_min, x_max, y_max = core
    clip = box(
        -180.0 if math.isinf(x_min) else mercantile.ul(int(x_min), 0, zoom).lng,
        -90.0 if math.isinf(y_max) else mercantile.ul(0, int(y_max), zoom).lat,
        180.0 if math.isinf(x_max) else mercantile.ul(int(x_max), 0, zoom).lng,
        90.0 if math.isinf(y_min) else mercantile.ul(0, int(y_min), zoom).lat,
    )
    kept = []
    for feature in features:
        geometry = shape(feature["geometry"]) if feature.get("geometry") else None
        if geometry is None or geometry.is_empty:
            if keep_unplaced:
                kept.append(feature)
            continue
        if geometry.geom_type in _LINES:
            lines = [part for part in shapely.get_parts(geometry.intersection(clip)) if part.geom_type == "LineString"]
            if lines:
                kept.append({**feature, "geometry": mapping(lines[0] if len(lines) == 1 else MultiLineString(lines))})
            continue
        point = geometry.representative_point()
        tile = mercantile.tile(point.x, point.y, zoom)
        if x_min <= tile.x < x_max and y_min <= tile.y < y_max:
            kept.append(feature)
    return kept
